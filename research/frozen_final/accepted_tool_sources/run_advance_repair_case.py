#!/usr/bin/env python3
"""Run one explicitly reused development case with advance-only arbitration.

This entry point never edits frozen source. The real robot simulator and models
are loaded only by main(), when the user launches this child on the GPU host.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import copy
import hashlib
import importlib
import json
from pathlib import Path
import sys

from classical_first_advance import REPAIR_SPEC, REPAIR_VERSION, build_controller_class

VERSION = 'classical_first_advance_development_v1'
ORIGINAL_VERSION = 'action_target_final_110_control_v1'
CASE = 'fresh_combined_1'
METHODS = ('PPO_learned_filter', 'CFM_learned_filter')
SOURCE_SNAPSHOT_SHA256 = '50fb880f7f1879215d42d033827c85f22eb734c0419b5cba89c5bc21d42460db'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding='ascii'))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_new_json(path, value):
    with Path(path).open('x', encoding='ascii') as stream:
        json.dump(value, stream, ensure_ascii=True, allow_nan=False, indent=2)
        stream.write('\n')


def verify_frozen_runner(job_dir):
    """Bind only copied runner files; the parent verifies the complete source."""
    job = Path(job_dir).resolve()
    index = job / 'source_final_files.sha256'
    require(index.is_file() and digest(index) == SOURCE_SNAPSHOT_SHA256,
            'Original R2 source index is missing or changed')
    expected = {}
    for line in index.read_text(encoding='ascii').splitlines():
        require(len(line) >= 67 and line[64:66] in ('  ', ' *'), 'Invalid source index entry')
        sha, name = line[:64], line[66:]
        if name.startswith('./'):
            name = name[2:]
        require(name not in expected, 'Duplicate original source index path')
        expected[name] = sha
    frozen = job / 'frozen_runner'
    require(frozen.is_dir() and not frozen.is_symlink(), 'Frozen runner directory missing')
    files = sorted(frozen.iterdir())
    require(files, 'Frozen runner directory is empty')
    for path in files:
        require(path.is_file() and not path.is_symlink(), 'Unexpected frozen runner entry')
        require(expected.get('sources/' + path.name) == digest(path),
                'Frozen runner source differs: ' + path.name)
    for name in ('run_final_case.py', 'final_execution.py', 'far_progress_controller.py'):
        require((frozen / name).is_file(), 'Missing frozen runner entry: ' + name)
    return frozen


def development_metadata(protocol, condition):
    """Keep historical reset identity while correcting the evaluation role."""
    return dict(
        evaluation_role='development_repair', held_out_test=False,
        test_case_reused_for_development=True, source_condition_split=condition['split'],
        historical_source_condition=copy.deepcopy(condition),
        original_final_evaluation_version=ORIGINAL_VERSION,
        final_evaluation_version=VERSION, final_method_version=VERSION,
        runtime_method_version=VERSION, repair_execution_version=VERSION,
        repair_method_version=VERSION,
        repair_version=REPAIR_VERSION, repair_spec=copy.deepcopy(REPAIR_SPEC),
        final_freeze_snapshot_sha256=protocol['freeze_snapshot_sha256'],
        frozen_R2_source_snapshot_sha256=SOURCE_SNAPSHOT_SHA256,
        protocol='Development-only advance arbitration repair on an exposed R2 case',
        rollout_scope='Reused exposed R2 fresh_combined_1 development comparison; not a held-out final test',
        historical_condition_split_retained_for_exact_reset_identity=True,
        task_success_definition_changed=False, terminal_hold_behavior_changed=False,
        actual_wheel_pose_used_for_control=False, contact_force_used_for_control=False,
        native_success_used_for_control_or_stopping=False,
    )


def apply_metadata(session, metadata):
    for name in ('metadata', 'summary'):
        value = getattr(session, name, None)
        if isinstance(value, dict):
            value.update(copy.deepcopy(metadata))


def snapshot_repair_sources(output):
    target = Path(output) / 'repair_sources'
    target.mkdir(exist_ok=False)
    records = []
    for name in ('run_advance_repair_case.py', 'classical_first_advance.py'):
        source = Path(__file__).resolve().with_name(name)
        data = source.read_bytes()
        (target / name).write_bytes(data)
        records.append(dict(path=name, sha256=hashlib.sha256(data).hexdigest()))
    write_new_json(target / 'repair_source_manifest.json', dict(
        repair_version=REPAIR_VERSION, execution_version=VERSION, sources=records,
        source_role='Additional repair wrapper; frozen sources remain separately unchanged'))
    return records


def wrap_session_factory(original_factory, protocol):
    def factory(project, condition, expected_reset, on_reset):
        metadata = development_metadata(protocol, condition)

        def repaired_reset(current, frame, snapshot):
            require(current.control == current.recorder.batches == 0,
                    'Repair metadata must precede every control and physics step')
            if on_reset is not None:
                on_reset(current, frame, snapshot)
            apply_metadata(current, metadata)
            sources = snapshot_repair_sources(current.out)
            write_new_json(Path(current.out) / 'repair_reset_metadata.json', dict(
                **metadata, control=0, physics_samples=0,
                original_fixture_callback_invoked=on_reset is not None,
                repair_sources=sources))
            current._save_metadata()
            print('ADVANCE_REPAIR_RESET_BOUND case=' + CASE + ' role=development_repair held_out_test=False', flush=True)

        BaseSession = original_factory(project, condition, expected_reset, repaired_reset)

        class DevelopmentRepairSession(BaseSession):
            def _save_metadata(self):
                # Original constructors/reset callbacks write several times.
                # Correct the role on every canonical write, including errors.
                apply_metadata(self, metadata)
                return super()._save_metadata()

        return DevelopmentRepairSession
    return factory


@contextmanager
def install_repair(runner, execution, controller_module, protocol):
    original_controller = controller_module.FarProgressController
    original_factory = runner.final_session_factory
    original_runner_version = runner.VERSION
    original_execution_version = execution.VERSION
    try:
        controller_module.FarProgressController = build_controller_class(original_controller)
        runner.final_session_factory = wrap_session_factory(original_factory, protocol)
        runner.VERSION = execution.VERSION = VERSION
        yield
    finally:
        controller_module.FarProgressController = original_controller
        runner.final_session_factory = original_factory
        runner.VERSION = original_runner_version
        execution.VERSION = original_execution_version


def summarize_repair(run_dir):
    rows = [json.loads(line) for line in (Path(run_dir) / 'filter_actions.jsonl').read_text().splitlines()]
    require([row['control'] for row in rows] == list(range(1, 111)), 'Repair action coverage differs')
    require(all(row.get('repair_version') == REPAIR_VERSION for row in rows), 'Repair diagnostic coverage differs')
    selected = [row['control'] for row in rows if row['repair_arbitration']['selected_classical_priority']]
    executed_learned = [row['control'] for row in rows if row['decision'] == 'learned_candidate']
    advanced = [row['control'] for row in rows if row.get('phase') == 'advance']
    result = dict(
        repair_version=REPAIR_VERSION, evaluation_role='development_repair', held_out_test=False,
        test_case_reused_for_development=True,
        classical_priority_selected_controls=selected,
        additional_candidate_checked_controls=[row['control'] for row in rows
            if row['repair_arbitration']['additional_candidate_checked']],
        original_preserved_controls=[row['control'] for row in rows
            if not row['repair_arbitration']['selected_classical_priority']],
        first_advance_control=min(advanced) if advanced else None,
        executed_learned_candidate_controls=executed_learned,
        executed_learned_candidate_outside_advance_controls=[row['control'] for row in rows
            if row['decision'] == 'learned_candidate' and row.get('phase') != 'advance'],
        model_evaluation_count_is_not_execution_count=True,
        new_physical_controls=110,
    )
    bridge_path = Path(run_dir) / 'runtime_bridge_summary.json'
    bridge = read(bridge_path)
    bridge.update(repair_arbitration_summary=result)
    # This adds repair counters to the newly produced bridge; frozen files are untouched.
    bridge_path.write_text(json.dumps(bridge, ensure_ascii=True, allow_nan=False, indent=2) + '\n', encoding='ascii')
    write_new_json(Path(run_dir) / 'repair_arbitration_summary.json', result)
    return result


def run(args):
    require(args.method in METHODS, 'Only the two learned development methods are authorized')
    job = Path(args.job_dir).resolve()
    protocol = read(job / 'protocol.json')
    require(protocol['final_evaluation_version'] == VERSION and protocol['control_horizon'] == 110,
            'Repair protocol version or horizon differs')
    require(CASE in protocol['conditions'], 'Reused development case is missing')
    require(protocol['conditions'][CASE]['id'] == CASE
        and protocol['conditions'][CASE]['split'] in ('test', 'test_reserved'),
        'Historical reset condition identity changed')
    require(protocol.get('repair_spec', REPAIR_SPEC) == REPAIR_SPEC, 'Repair specification differs')
    require((job / 'source_development').is_dir(), 'Cloned frozen source development is missing')
    for path in (job / 'cases' / CASE / 'case_fixture.json',
                 job / 'cases' / CASE / 'rollouts' / 'PPO_only' / 'reset_snapshot.json'):
        require(path.is_file(), 'Copied frozen reset/fixture reference missing: ' + str(path))
    frozen = verify_frozen_runner(job)
    sys.path.insert(0, str(frozen))
    modules = [importlib.import_module(name) for name in
               ('run_final_case', 'final_execution', 'far_progress_controller')]
    for module in modules:
        require(Path(module.__file__).resolve().parent == frozen,
                'Frozen runner module resolved outside verified source: ' + module.__name__)
    runner, execution, controller_module = modules
    original_sources = {path.name: digest(path) for path in frozen.iterdir()}
    namespace = argparse.Namespace(project_dir=Path(args.project_dir).resolve(), output_dir=job,
                                  case=CASE, method=args.method)
    with install_repair(runner, execution, controller_module, protocol):
        runner.run_case(namespace, protocol)
    require(original_sources == {path.name: digest(path) for path in frozen.iterdir()},
            'Frozen runner source mutated during development repair')
    result = summarize_repair(job / 'cases' / CASE / 'rollouts' / args.method)
    print('ADVANCE_REPAIR_CASE_COMPLETE ' + json.dumps(dict(case=CASE, method=args.method, **result)), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-dir', type=Path, required=True)
    parser.add_argument('--job-dir', type=Path, required=True)
    parser.add_argument('--method', choices=METHODS, required=True)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
