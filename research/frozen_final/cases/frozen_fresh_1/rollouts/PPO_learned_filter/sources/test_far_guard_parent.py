"""Pure fake-record tests for the development runner's preservation gate."""
import copy
from pathlib import Path
import unittest
from unittest.mock import patch
from run_far_guard_job import compare_prefix

class Tests(unittest.TestCase):
    def records(self):
        actions=[dict(control=k,executed_action=[0.]*7,ppo_proposal=[0.]*7,
            decision='learned_candidate',phase='ppo') for k in range(1,101)]
        frames=[dict(event='frame',step=k,observation=[0.]*7,joint_positions=[0.]*13,
            tcp_pose_p_qwxyz=[0.]*7,wheel_pose_p_qwxyz=[0.]*7,hub_pose_p_qwxyz=[0.]*7,
            leg_pose_p_qwxyz=[0.]*7,native_success=False,is_grasped=True) for k in range(101)]
        return actions,frames

    def invoke(self,method,expected,new_actions,new_frames,old_actions,old_frames):
        proposer='PPO' if method.startswith('PPO') else 'CFM'
        audit={'cases':{proposer:{'case':{'first_old_action_would_change_control':expected}}}}
        def rows(path):
            new=method in str(path)
            return (new_actions if new else old_actions) if path.name=='filter_actions.jsonl' else (new_frames if new else old_frames)
        with patch('run_far_guard_job.rows',side_effect=rows):
            return compare_prefix(Path('/unused_fake_record_root'),'case',method,audit)

    def test_PPO_requires_all_hundred_states_to_reproduce(self):
        old,frames=self.records();new=copy.deepcopy(old);current=copy.deepcopy(frames)
        result=self.invoke('PPO_far_guard',None,new,current,old,frames)
        self.assertEqual(result['checked_controls'],100)
        self.assertTrue(result['full_PPO_reproduction'])
        current[100]['joint_positions'][0]=.001
        with self.assertRaises(ValueError):self.invoke('PPO_far_guard',None,new,current,old,frames)

    def test_CFM_changes_at_twelve_and_requires_eleven_state_prefix(self):
        old,frames=self.records();new=copy.deepcopy(old)
        new[11]['executed_action'][0]=.01
        result=self.invoke('CFM_far_guard',12,new,frames,old,frames)
        self.assertEqual(result['checked_controls'],11)
        self.assertEqual(result['first_changed_control'],12)
        new[10]['executed_action'][0]=.01
        with self.assertRaises(ValueError):self.invoke('CFM_far_guard',12,new,frames,old,frames)

if __name__=='__main__':unittest.main()
