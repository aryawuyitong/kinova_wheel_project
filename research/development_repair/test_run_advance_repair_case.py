"""Synthetic interface tests; no frozen model, CAD engine or simulator loads."""
import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import run_advance_repair_case as child


class ChildInterfaceTests(unittest.TestCase):
    def protocol(self):
        return dict(freeze_snapshot_sha256='new-development-freeze',
                    final_evaluation_version=child.VERSION, control_horizon=110)

    def test_metadata_explicitly_marks_exposed_test_condition_as_development(self):
        condition = dict(id=child.CASE, split='test', wheel_offset_seat_mm=[1., 2., 0.])
        original = copy.deepcopy(condition)
        result = child.development_metadata(self.protocol(), condition)
        self.assertEqual(condition, original)
        self.assertFalse(result['held_out_test'])
        self.assertTrue(result['test_case_reused_for_development'])
        self.assertEqual(result['source_condition_split'], 'test')
        self.assertEqual(result['evaluation_role'], 'development_repair')
        self.assertEqual(result['final_evaluation_version'], child.VERSION)
        self.assertFalse(result['actual_wheel_pose_used_for_control'])

    def test_session_factory_calls_original_callback_once_before_source_snapshot(self):
        condition = dict(id=child.CASE, split='test')
        callbacks = []
        saves = []
        captured = {}
        with tempfile.TemporaryDirectory() as directory:
            class Base:
                def __init__(self):
                    self.out = Path(directory)
                    self.metadata = dict(held_out_test=True)
                    self.summary = dict(held_out_test=True)
                    self.control = 0
                    self.recorder = SimpleNamespace(batches=0)
                    self._save_metadata()

                def _save_metadata(self):
                    saves.append((self.metadata.copy(), self.summary.copy()))

            def original_factory(project, exact_condition, expected, callback):
                captured.update(project=project, condition=exact_condition,
                                expected=expected, callback=callback)
                return Base

            def original_callback(session, frame, snapshot):
                callbacks.append((frame, snapshot))
                session.metadata.update(held_out_test=True, from_original=True)
                session._save_metadata()

            expected = {'training_condition': condition}
            factory = child.wrap_session_factory(original_factory, self.protocol())
            Session = factory('project', condition, expected, original_callback)
            session = Session()
            captured['callback'](session, {'step': 0}, {'control_step': 0})
            self.assertEqual(captured['condition'], condition)
            self.assertIs(captured['expected'], expected)
            self.assertEqual(len(callbacks), 1)
            self.assertTrue(all(not meta['held_out_test'] and not summary['held_out_test']
                                for meta, summary in saves))
            self.assertTrue(session.metadata['from_original'])
            record = child.read(Path(directory) / 'repair_reset_metadata.json')
            self.assertEqual(record['physics_samples'], 0)
            self.assertFalse(record['held_out_test'])
            for item in record['repair_sources']:
                self.assertEqual(child.digest(Path(directory) / 'repair_sources' / item['path']), item['sha256'])

    def test_callback_refuses_to_label_after_motion_started(self):
        called = []
        def original_factory(project, condition, expected, callback):
            called.append(callback)
            return type('Base', (), {})
        child.wrap_session_factory(original_factory, self.protocol())(
            None, dict(id=child.CASE, split='test'), None, None)
        current = SimpleNamespace(control=1, recorder=SimpleNamespace(batches=1))
        with self.assertRaisesRegex(ValueError, 'precede'):
            called[0](current, {}, {})

    def test_install_restores_modules_even_after_failure(self):
        class Controller:
            pass
        original_factory = lambda *args: None
        runner = SimpleNamespace(final_session_factory=original_factory, VERSION='old-runner')
        execution = SimpleNamespace(VERSION='old-execution')
        controller_module = SimpleNamespace(FarProgressController=Controller)
        with self.assertRaisesRegex(RuntimeError, 'synthetic failure'):
            with child.install_repair(runner, execution, controller_module, self.protocol()):
                self.assertEqual(runner.VERSION, child.VERSION)
                self.assertEqual(execution.VERSION, child.VERSION)
                self.assertTrue(issubclass(controller_module.FarProgressController, Controller))
                raise RuntimeError('synthetic failure')
        self.assertIs(controller_module.FarProgressController, Controller)
        self.assertIs(runner.final_session_factory, original_factory)
        self.assertEqual(runner.VERSION, 'old-runner')
        self.assertEqual(execution.VERSION, 'old-execution')

    def test_frozen_runner_index_rejects_a_changed_source(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            frozen = root / 'frozen_runner'
            frozen.mkdir()
            lines = []
            for name in ('run_final_case.py', 'final_execution.py', 'far_progress_controller.py'):
                (frozen / name).write_text('# Synthetic frozen fixture\n', encoding='ascii')
                lines.append(child.digest(frozen / name) + '  sources/' + name)
            index = root / 'source_final_files.sha256'
            index.write_text('\n'.join(lines) + '\n', encoding='ascii')
            with patch.object(child, 'SOURCE_SNAPSHOT_SHA256', child.digest(index)):
                self.assertEqual(child.verify_frozen_runner(root), frozen.resolve())
                (frozen / 'final_execution.py').write_text('# Changed\n', encoding='ascii')
                with self.assertRaisesRegex(ValueError, 'differs'):
                    child.verify_frozen_runner(root)

    def test_bridge_counts_actual_learned_execution_not_inference(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = []
            for control in range(1, 111):
                prioritized = control >= 44
                rows.append(dict(control=control, repair_version=child.REPAIR_VERSION,
                    decision='classical_advance_priority' if prioritized else 'learned_candidate',
                    phase='advance' if prioritized else 'align',
                    repair_arbitration=dict(selected_classical_priority=prioritized,
                                            additional_candidate_checked=prioritized)))
            (root / 'filter_actions.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))
            (root / 'runtime_bridge_summary.json').write_text(json.dumps(dict(learned_model_evaluations=110)))
            result = child.summarize_repair(root)
            self.assertEqual(result['first_advance_control'], 44)
            self.assertEqual(len(result['classical_priority_selected_controls']), 67)
            self.assertEqual(len(result['executed_learned_candidate_controls']), 43)
            self.assertEqual(child.read(root / 'runtime_bridge_summary.json')['learned_model_evaluations'], 110)


if __name__ == '__main__':
    unittest.main()
