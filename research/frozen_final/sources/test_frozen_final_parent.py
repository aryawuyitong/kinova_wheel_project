"""Focused synthetic staging/freeze checks; no checkpoint is deserialized."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import run_frozen_final_job as parent


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value)+'\n' if isinstance(value,dict) else value,encoding='ascii')


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


class ParentTests(unittest.TestCase):
    def test_selected_source_copy_and_tampering_detection(self):
        with tempfile.TemporaryDirectory() as folder:
            base=Path(folder);source=base/'repair';output=base/'output';output.mkdir()
            for sub in ('source_development','frozen_runner','source_frozen_method','repair_freeze','sources'):
                write(source/sub/'fixture.txt','synthetic frozen source\n')
            write(source/'advance_repair_comparison.json',dict(strict_development_target_passed=True))
            write(source/parent.REPAIR_INDEX,'synthetic source index\n')
            verified=dict(files_sha256={p.relative_to(source).as_posix():digest(p) for p in source.rglob('*') if p.is_file()})
            parent.copy_repair_inputs(source,output,verified)
            parent.verify_staged(output,'source_selection.json')
            record=parent.read(output/'source_selection.json')
            self.assertEqual(record['source_repair_snapshot_sha256'],parent.REPAIR_SHA)
            self.assertIn('accepted_repair_freeze/fixture.txt',record['copied_relative_paths'].values())
            write(output/'frozen_runner/fixture.txt','tampered\n')
            with self.assertRaisesRegex(ValueError,'Immutable staged source changed'):
                parent.verify_staged(output,'source_selection.json')

    def test_concrete_freeze_and_protocol_template_precede_outcomes(self):
        with tempfile.TemporaryDirectory() as folder:
            base=Path(folder);output=base/'output';source=base/'R2';project=base/'project';package=base/'package'
            output.mkdir();package.mkdir()
            hashes={}
            for file,key in (('PPO.pt','PPO_checkpoint_sha256'),('CFM.pt','CFM_checkpoint_sha256'),('action_target.pt','action_target_checkpoint_sha256')):
                path=output/'source_frozen_method/models'/file;write(path,'synthetic '+file+'\n');hashes[key]=digest(path)
            for sub in ('calibration','normalization','sources'):
                write(output/'source_frozen_method'/sub/'fixture.txt','unchanged '+sub+'\n')
            write(output/'source_frozen_method/runtime_contract.json',dict(original=True))
            write(source/'frozen_method/method_freeze.json',hashes)
            external=project/'runs/gripper-ppo-order2-baseline-1048576-20261102T173918.353732Z/final_ckpt.pt'
            write(external,'synthetic PPO.pt\n')
            for name in ('run_frozen_final_case.py','run_frozen_final_job.py','classical_first_advance.py','final_plan.py','final_test_plan.json','repair_spec.json'):
                write(package/name,'{}\n')
            protocol=dict(control_horizon=110,fixtures={},new_training_runs=0)
            sha=parent.freeze_method(project,source,output,package,protocol)
            parent.verify_snapshot(output/'frozen_method','freeze_files.sha256',sha)
            meta=parent.read(output/'frozen_method/method_freeze.json')
            self.assertTrue(meta['frozen_before_final_rollouts']);self.assertFalse(meta['new_outcomes_observed'])
            self.assertEqual(meta['planned_rollouts'],12);self.assertTrue(meta['shared_filtered_arbitration'])
            self.assertEqual(parent.read(output/'frozen_method/protocol_template.json'),protocol)
            for name in ('PPO.pt','CFM.pt','action_target.pt'):
                self.assertEqual((output/'frozen_method/models'/name).read_bytes(),(output/'source_frozen_method/models'/name).read_bytes())

    def test_initial_vector_binds_actual_actor_and_robot_state(self):
        reset=dict(actor_states=dict(wheel_pose_p_qwxyz=list(range(7)),hub_pose_p_qwxyz=list(range(7,14))),
            robot_state=dict(qpos=[.1]*13),observation=[.2]*7)
        vector=parent.initial_vector(reset)
        self.assertEqual(len(vector),34);self.assertEqual(vector[:14],list(range(14)))
        self.assertEqual(vector[14:27],[.1]*13);self.assertEqual(vector[-7:],[.2]*7)


if __name__=='__main__':unittest.main()
