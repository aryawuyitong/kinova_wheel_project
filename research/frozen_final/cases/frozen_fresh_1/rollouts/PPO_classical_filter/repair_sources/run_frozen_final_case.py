#!/usr/bin/env python3
"""One new-condition final trial of the frozen accepted advance arbitration.

The frozen runner is changed only in memory. Runtime models, geometry and
physics load only when the user launches main() on the GPU host.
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

VERSION = 'classical_first_advance_final_v1'
ORIGINAL_VERSION = 'action_target_final_110_control_v1'
CASES = ('frozen_fresh_1', 'frozen_fresh_2')
METHODS = ('PPO_only', 'PPO_classical_filter', 'PPO_learned_filter',
           'CFM_only', 'CFM_classical_filter', 'CFM_learned_filter')
SOURCE_FINAL_SHA256 = '50fb880f7f1879215d42d033827c85f22eb734c0419b5cba89c5bc21d42460db'
ACCEPTED_REPAIR_SHA256 = 'c70ced7dc1489dc426a4c70294de34a3f51eb3b873accab5fecaf88aa55b3b48'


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


def read_index(path, expected_sha):
    require(Path(path).is_file() and digest(path) == expected_sha,
            'Frozen source index is missing or changed: ' + str(path))
    entries = {}
    for line in Path(path).read_text(encoding='ascii').splitlines():
        require(len(line) >= 67 and line[64:66] in ('  ', ' *'), 'Invalid source index entry')
        name = line[66:]
        if name.startswith('./'):
            name = name[2:]
        require(name not in entries, 'Duplicate source index path')
        entries[name] = line[:64]
    return entries


def verify_frozen_sources(job_dir):
    """The parent verifies full source trees; bind the child-used files here."""
    job = Path(job_dir).resolve()
    entries = read_index(job / 'source_final_files.sha256', SOURCE_FINAL_SHA256)
    frozen = job / 'frozen_runner'
    require(frozen.is_dir() and not frozen.is_symlink(), 'Frozen runner directory missing')
    files = sorted(frozen.iterdir())
    require(files, 'Frozen runner directory is empty')
    for path in files:
        require(path.is_file() and not path.is_symlink(), 'Unexpected frozen runner entry')
        require(entries.get('sources/' + path.name) == digest(path),
                'Frozen runner source differs: ' + path.name)
    for name in ('run_final_case.py', 'final_execution.py', 'far_progress_controller.py'):
        require((frozen / name).is_file(), 'Missing frozen runner entry: ' + name)
    accepted = read_index(job / 'source_accepted_repair_files.sha256', ACCEPTED_REPAIR_SHA256)
    factory = Path(__file__).resolve().with_name('classical_first_advance.py')
    require(accepted.get('sources/classical_first_advance.py') == digest(factory),
            'Classical-first advance factory differs from the accepted repair')
    return frozen


def final_metadata(protocol, condition, method):
    """Label new final conditions without inheriting development-case labels."""
    require(condition['id'] in CASES and condition['split'] in ('test', 'test_reserved'),
            'Final condition is not a newly declared test condition')
    require(method in METHODS, 'Unknown final method')
    return dict(
        evaluation_role='independent_final_test', independent_final_test=True,
        held_out_test=True, test_case_reused_for_development=False,
        test_case=condition['id'], source_condition_split=condition['split'],
        test_condition=copy.deepcopy(condition), validation_condition=copy.deepcopy(condition),
        training_condition=copy.deepcopy(condition),
        original_final_evaluation_version=ORIGINAL_VERSION,
        final_evaluation_version=VERSION, final_method_version=VERSION,
        runtime_method_version=VERSION, repair_execution_version=VERSION,
        repair_method_version=VERSION, repair_version=REPAIR_VERSION,
        repair_spec=copy.deepcopy(REPAIR_SPEC),
        final_freeze_snapshot_sha256=protocol['freeze_snapshot_sha256'],
        source_R2_final_snapshot_sha256=SOURCE_FINAL_SHA256,
        accepted_repair_snapshot_sha256=ACCEPTED_REPAIR_SHA256,
        accepted_advance_arbitration_enabled=not method.endswith('_only'),
        final_trial_method=method,
        protocol='Independent new-condition final test of the frozen accepted advance arbitration',
        rollout_scope='Predeclared frozen_fresh independent initial-condition final test; no fitting, selection or parameter changes',
        task_success_definition_changed=False, terminal_hold_behavior_changed=False,
        actual_wheel_pose_used_for_control=False, contact_force_used_for_control=False,
        native_success_used_for_control_or_stopping=False,
    )


def apply_metadata(session, metadata):
    for name in ('metadata', 'summary'):
        value = getattr(session, name, None)
        if isinstance(value, dict):
            value.update(copy.deepcopy(metadata))


def snapshot_final_sources(output):
    target = Path(output) / 'repair_sources'
    target.mkdir(exist_ok=False)
    records = []
    for name in ('run_frozen_final_case.py', 'classical_first_advance.py'):
        source = Path(__file__).resolve().with_name(name)
        data = source.read_bytes()
        (target / name).write_bytes(data)
        records.append(dict(path=name, sha256=hashlib.sha256(data).hexdigest()))
    write_new_json(target / 'final_wrapper_source_manifest.json', dict(
        repair_version=REPAIR_VERSION, execution_version=VERSION,
        accepted_repair_snapshot_sha256=ACCEPTED_REPAIR_SHA256, sources=records,
        source_role='Final wrapper and byte-identical accepted repair factory; frozen runner sources remain separate'))
    return records


def wrap_session_factory(original_factory, protocol, method):
    def factory(project, condition, expected_reset, on_reset):
        metadata = final_metadata(protocol, condition, method)

        def final_reset(current, frame, snapshot):
            require(current.control == current.recorder.batches == 0,
                    'Final metadata must precede every control and physics step')
            if on_reset is not None:
                on_reset(current, frame, snapshot)
            apply_metadata(current, metadata)
            sources = snapshot_final_sources(current.out)
            write_new_json(Path(current.out) / 'final_reset_metadata.json', dict(
                **metadata, control=0, physics_samples=0,
                original_fixture_callback_invoked=on_reset is not None,
                additional_sources=sources))
            current._save_metadata()
            print('FROZEN_FINAL_RESET_BOUND case=' + condition['id']
                  + ' role=independent_final_test held_out_test=True', flush=True)

        BaseSession = original_factory(project, condition, expected_reset, final_reset)

        class IndependentFinalSession(BaseSession):
            def _save_metadata(self):
                apply_metadata(self, metadata)
                return super()._save_metadata()

        return IndependentFinalSession
    return factory


@contextmanager
def install_frozen_method(runner, execution, controller_module, protocol, method):
    original_controller = controller_module.FarProgressController
    original_factory = runner.final_session_factory
    original_runner_version = runner.VERSION
    original_execution_version = execution.VERSION
    try:
        # Unfiltered branches do not construct this controller. Both filtered
        # modes share exactly the accepted runtime-only arbitration factory.
        controller_module.FarProgressController = build_controller_class(original_controller)
        runner.final_session_factory = wrap_session_factory(original_factory, protocol, method)
        runner.VERSION = execution.VERSION = VERSION
        yield
    finally:
        controller_module.FarProgressController = original_controller
        runner.final_session_factory = original_factory
        runner.VERSION = original_runner_version
        execution.VERSION = original_execution_version


def summarize_final(run_dir, case, method):
    rows = [json.loads(line) for line in (Path(run_dir) / 'filter_actions.jsonl').read_text().splitlines()]
    require([row['control'] for row in rows] == list(range(1, 111)), 'Final action coverage differs')
    filtered = not method.endswith('_only')
    learned = '_learned_' in method
    if filtered:
        require(all(row.get('repair_version') == REPAIR_VERSION for row in rows),
                'Accepted arbitration diagnostic coverage differs')
    else:
        require(all(row['decision'] == 'unfiltered' and not row.get('repair_arbitration') for row in rows),
                'Unfiltered branch unexpectedly used arbitration')
    bridge_path = Path(run_dir) / 'runtime_bridge_summary.json'
    bridge = read(bridge_path)
    expected_inference = 110 if learned else 0
    require(bridge['learned_model_evaluations'] == expected_inference
        and bridge['learned_action_target_evaluations'] == expected_inference,
        'Final learned-model evaluation count differs')
    selected = [row['control'] for row in rows
                if filtered and row['repair_arbitration']['selected_classical_priority']]
    advanced = [row['control'] for row in rows if row.get('phase') == 'advance']
    result = dict(
        case=case, method=method, repair_version=REPAIR_VERSION,
        final_evaluation_version=VERSION, evaluation_role='independent_final_test',
        held_out_test=True, test_case_reused_for_development=False,
        accepted_repair_snapshot_sha256=ACCEPTED_REPAIR_SHA256,
        arbitration_enabled=filtered, classical_priority_selected_controls=selected,
        additional_candidate_checked_controls=[row['control'] for row in rows
            if filtered and row['repair_arbitration']['additional_candidate_checked']],
        first_advance_control=min(advanced) if advanced else None,
        executed_learned_candidate_controls=[row['control'] for row in rows if row['decision'] == 'learned_candidate'],
        executed_learned_candidate_outside_advance_controls=[row['control'] for row in rows
            if row['decision'] == 'learned_candidate' and row.get('phase') != 'advance'],
        learned_model_evaluations=expected_inference,
        model_evaluation_count_is_not_execution_count=True, new_physical_controls=110,
    )
    bridge.update(final_arbitration_summary=result)
    bridge_path.write_text(json.dumps(bridge, ensure_ascii=True, allow_nan=False, indent=2) + '\n', encoding='ascii')
    write_new_json(Path(run_dir) / 'final_arbitration_summary.json', result)
    return result


def run(args):
    require(args.method in METHODS and args.case in CASES, 'Unknown predeclared final trial')
    job = Path(args.job_dir).resolve()
    protocol = read(job / 'protocol.json')
    require(protocol['final_evaluation_version'] == VERSION and protocol['control_horizon'] == 110,
            'Frozen final protocol version or horizon differs')
    require(set(protocol['conditions']) == set(CASES), 'Frozen final conditions differ')
    final_metadata(protocol, protocol['conditions'][args.case], args.method)
    require(protocol['accepted_repair_snapshot_sha256'] == ACCEPTED_REPAIR_SHA256
        and protocol['source_final_snapshot_sha256'] == SOURCE_FINAL_SHA256,
        'Accepted repair or original final source provenance differs')
    require(protocol.get('repair_spec', REPAIR_SPEC) == REPAIR_SPEC, 'Accepted arbitration specification differs')
    require((job / 'source_development').is_dir(), 'Frozen source development is missing')
    if args.method != 'PPO_only':
        for path in (job / 'cases' / args.case / 'case_fixture.json',
                     job / 'cases' / args.case / 'rollouts' / 'PPO_only' / 'reset_snapshot.json'):
            require(path.is_file(), 'New paired reset/fixture reference missing: ' + str(path))
    else:
        require(not (job / 'cases' / args.case / 'case_fixture.json').exists(),
                'The first new final reset must create its own fixture')
    frozen = verify_frozen_sources(job)
    sys.path.insert(0, str(frozen))
    modules = [importlib.import_module(name) for name in
               ('run_final_case', 'final_execution', 'far_progress_controller')]
    for module in modules:
        require(Path(module.__file__).resolve().parent == frozen,
                'Frozen module resolved outside verified source: ' + module.__name__)
    runner, execution, controller_module = modules
    original_sources = {path.name: digest(path) for path in frozen.iterdir()}
    namespace = argparse.Namespace(project_dir=Path(args.project_dir).resolve(), output_dir=job,
                                  case=args.case, method=args.method)
    with install_frozen_method(runner, execution, controller_module, protocol, args.method):
        runner.run_case(namespace, protocol)
    require(original_sources == {path.name: digest(path) for path in frozen.iterdir()},
            'Frozen runner source mutated during final execution')
    result = summarize_final(job / 'cases' / args.case / 'rollouts' / args.method,
                             args.case, args.method)
    print('FROZEN_FINAL_CASE_COMPLETE ' + json.dumps(result), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-dir', type=Path, required=True)
    parser.add_argument('--job-dir', type=Path, required=True)
    parser.add_argument('--case', choices=CASES, required=True)
    parser.add_argument('--method', choices=METHODS, required=True)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
