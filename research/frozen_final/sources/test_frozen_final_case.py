"""Synthetic child interfaces; no model, geometry engine or physics loads."""
import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import run_frozen_final_case as child


class FrozenFinalChildTests(unittest.TestCase):
    def protocol(self):
        return dict(freeze_snapshot_sha256='new-final-freeze',
                    accepted_repair_snapshot_sha256=child.ACCEPTED_REPAIR_SHA256,
                    source_final_snapshot_sha256=child.SOURCE_FINAL_SHA256)

    def test_only_new_conditions_are_independent_final_tests(self):
        condition = dict(id='frozen_fresh_1', split='test', family='new_family')
        original = copy.deepcopy(condition)
        for method in child.METHODS:
            meta = child.final_metadata(self.protocol(), condition, method)
            self.assertTrue(meta['held_out_test'])
            self.assertFalse(meta['test_case_reused_for_development'])
            self.assertEqual(meta['evaluation_role'], 'independent_final_test')
            self.assertEqual(meta['test_case'], 'frozen_fresh_1')
            self.assertEqual(meta['accepted_advance_arbitration_enabled'], not method.endswith('_only'))
        self.assertEqual(original, condition)
        with self.assertRaisesRegex(ValueError, 'newly declared'):
            child.final_metadata(self.protocol(), dict(id='fresh_combined_1', split='test'), 'PPO_only')

    def test_factory_labels_all_canonical_saves_and_calls_original_reset_once(self):
        captured = {}
        saves = []
        calls = []
        condition = dict(id='frozen_fresh_2', split='test')
        with tempfile.TemporaryDirectory() as directory:
            class Base:
                def __init__(self):
                    self.out = Path(directory)
                    self.metadata = dict(held_out_test=False, test_case='fresh_combined_1')
                    self.summary = dict(held_out_test=False)
                    self.control = 0
                    self.recorder = SimpleNamespace(batches=0)
                    self._save_metadata()

                def _save_metadata(self):
                    saves.append((self.metadata.copy(), self.summary.copy()))

            def original_factory(project, exact_condition, expected, callback):
                captured.update(condition=exact_condition, expected=expected, callback=callback)
                return Base

            def original_reset(session, frame, snapshot):
                calls.append((frame, snapshot))
                session.metadata['held_out_test'] = False
                session._save_metadata()

            Session = child.wrap_session_factory(original_factory, self.protocol(), 'CFM_learned_filter')(
                'project', condition, None, original_reset)
            session = Session()
            captured['callback'](session, {'step': 0}, {'physics_samples': 0})
            self.assertEqual(captured['condition'], condition)
            self.assertIsNone(captured['expected'])
            self.assertEqual(len(calls), 1)
            self.assertTrue(all(meta['held_out_test'] and summary['held_out_test'] for meta, summary in saves))
            self.assertTrue(all(meta['test_case'] == 'frozen_fresh_2' for meta, _ in saves))
            record = child.read(Path(directory) / 'final_reset_metadata.json')
            self.assertEqual(record['control'], 0)
            self.assertTrue(record['held_out_test'])
            for source in record['additional_sources']:
                self.assertEqual(child.digest(Path(directory) / 'repair_sources' / source['path']), source['sha256'])

    def test_install_restores_versions_and_factory_after_error(self):
        class Controller:
            pass
        factory = lambda *args: None
        runner = SimpleNamespace(final_session_factory=factory, VERSION='original')
        execution = SimpleNamespace(VERSION='original-bridge')
        module = SimpleNamespace(FarProgressController=Controller)
        with self.assertRaises(RuntimeError):
            with child.install_frozen_method(runner, execution, module, self.protocol(), 'PPO_classical_filter'):
                self.assertEqual(runner.VERSION, child.VERSION)
                self.assertTrue(issubclass(module.FarProgressController, Controller))
                raise RuntimeError('Synthetic error')
        self.assertIs(module.FarProgressController, Controller)
        self.assertIs(runner.final_session_factory, factory)
        self.assertEqual(runner.VERSION, 'original')
        self.assertEqual(execution.VERSION, 'original-bridge')

    def test_accepted_factory_and_frozen_runner_hashes_are_bound(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            frozen = root / 'frozen_runner'
            frozen.mkdir()
            lines = []
            for name in ('run_final_case.py', 'final_execution.py', 'far_progress_controller.py'):
                (frozen / name).write_text('# Synthetic frozen source\n', encoding='ascii')
                lines.append(child.digest(frozen / name) + '  sources/' + name)
            original_index = root / 'source_final_files.sha256'
            original_index.write_text('\n'.join(lines) + '\n', encoding='ascii')
            factory = Path(child.__file__).with_name('classical_first_advance.py')
            accepted_index = root / 'source_accepted_repair_files.sha256'
            accepted_index.write_text(child.digest(factory) + '  sources/classical_first_advance.py\n', encoding='ascii')
            with patch.object(child, 'SOURCE_FINAL_SHA256', child.digest(original_index)), \
                 patch.object(child, 'ACCEPTED_REPAIR_SHA256', child.digest(accepted_index)):
                self.assertEqual(child.verify_frozen_sources(root), frozen.resolve())
                (frozen / 'run_final_case.py').write_text('# Changed\n', encoding='ascii')
                with self.assertRaisesRegex(ValueError, 'differs'):
                    child.verify_frozen_sources(root)

    def make_summary_fixture(self, directory, method):
        root = Path(directory)
        filtered = not method.endswith('_only')
        learned = '_learned_' in method
        rows = []
        for control in range(1, 111):
            row = dict(control=control, decision='unfiltered', phase='unfiltered')
            if filtered:
                advanced = control >= 44
                row.update(repair_version=child.REPAIR_VERSION, phase='advance' if advanced else 'align',
                    decision='classical_advance_priority' if advanced else 'learned_candidate' if learned else 'classical_align',
                    repair_arbitration=dict(selected_classical_priority=advanced, additional_candidate_checked=advanced))
            rows.append(row)
        (root / 'filter_actions.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))
        (root / 'runtime_bridge_summary.json').write_text(json.dumps(dict(
            learned_model_evaluations=110 if learned else 0,
            learned_action_target_evaluations=110 if learned else 0)))
        return root

    def test_all_six_methods_have_correct_inference_and_arbitration_counts(self):
        for method in child.METHODS:
            with self.subTest(method=method), tempfile.TemporaryDirectory() as directory:
                root = self.make_summary_fixture(directory, method)
                result = child.summarize_final(root, 'frozen_fresh_1', method)
                self.assertEqual(result['learned_model_evaluations'], 110 if '_learned_' in method else 0)
                self.assertEqual(result['arbitration_enabled'], not method.endswith('_only'))
                self.assertTrue(result['held_out_test'])
                self.assertFalse(result['test_case_reused_for_development'])

    def test_unfiltered_branch_rejects_accidental_arbitration(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self.make_summary_fixture(directory, 'PPO_only')
            rows = [json.loads(line) for line in (root / 'filter_actions.jsonl').read_text().splitlines()]
            rows[0]['repair_arbitration'] = {'selected_classical_priority': True}
            (root / 'filter_actions.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))
            with self.assertRaisesRegex(ValueError, 'Unfiltered'):
                child.summarize_final(root, 'frozen_fresh_1', 'PPO_only')


if __name__ == '__main__':
    unittest.main()
