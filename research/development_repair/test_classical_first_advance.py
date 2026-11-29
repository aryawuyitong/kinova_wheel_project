"""Synthetic arbitration tests; no model or physics is executed."""
import copy
import unittest
from classical_first_advance import build_controller_class,known_clear,REPAIR_VERSION,REPAIR_SPEC


def clear():return dict(passed=True,geometry_passed=True,status='clear',geometry_status='clear',unknown_geometry_states=0)


class FrozenStub:
    def __init__(self):
        self.decide_calls=0;self.feature_calls=0;self.check_calls=[];self.classical_calls=[]
        self.command=[.02,-.01,-.15,.03,0.,0.];self.check=clear();self.classical_error=None;self.check_error=None
        self.original=dict(decision='learned_candidate',phase='advance',executed_arm=[.1,0.,-.1,0.,0.,0.],
            selected_check=clear(),candidate_checks=dict(learned_candidate=clear()),estimated_state=dict(estimated_wheel_z_mm=69.),
            fallback_not_guaranteed_safe=False,terminal_hold_state=dict(active=False))
    @staticmethod
    def policy_spec():return dict(version='frozen_policy',unchanged=True)
    @staticmethod
    def guard_spec():return dict(version='frozen_guard')
    def decide(self,obs,*,residual_arm=None):
        self.decide_calls+=1;self.last_obs=obs;self.last_residual=residual_arm;return copy.deepcopy(self.original)
    def _classical_action(self,obs,state,phase):
        self.classical_calls.append((obs,state,phase))
        if self.classical_error:raise self.classical_error
        return self.command
    def _check(self,obs,action,*,alignment_release=False):
        self.check_calls.append((obs,list(action),alignment_release))
        if self.check_error:raise self.check_error
        return copy.deepcopy(self.check)
    def decide_from_features(self,obs,features90,*,residual_arm=None):
        self.feature_calls+=1;self.last_features=features90
        result=self.decide(obs,residual_arm=residual_arm);result['runtime_method_version']='old_wrapper';return result


class Tests(unittest.TestCase):
    def controller(self):return build_controller_class(FrozenStub)()

    def test_one_base_call_known_clear_classical_action_and_selection_binding(self):
        c=self.controller();obs=object();residual=[.2]*6;r=c.decide(obs,residual_arm=residual)
        self.assertEqual(c.decide_calls,1);self.assertEqual(len(c.classical_calls),1);self.assertEqual(len(c.check_calls),1)
        self.assertIs(c.last_obs,obs);self.assertIs(c.last_residual,residual)
        self.assertEqual(c.classical_calls[0][2],'advance');self.assertFalse(c.check_calls[0][2])
        self.assertEqual(r['decision'],'classical_advance_priority');self.assertEqual(r['executed_arm'],c.command)
        self.assertEqual(r['selected_check'],r['candidate_checks']['classical_advance_priority'])
        a=r['repair_arbitration'];self.assertTrue(a['selected_classical_priority'])
        self.assertEqual(a['original_decision'],'learned_candidate');self.assertEqual(a['original_executed_arm'],c.original['executed_arm'])
        self.assertEqual(a['original_selected_check'],c.original['selected_check']);self.assertEqual(a['classical_candidate_arm'],c.command)

    def test_all_other_phases_remain_unchanged(self):
        for phase in ('ppo','align','retreat','hold_estimated_target','terminal_hold','invalid'):
            c=self.controller();c.original['phase']=phase;before=copy.deepcopy(c.original)
            with self.subTest(phase=phase):
                r=c.decide(object())
                for k,v in before.items():self.assertEqual(r[k],v)
                self.assertEqual(c.decide_calls,1);self.assertEqual(c.classical_calls,[]);self.assertEqual(c.check_calls,[])
                self.assertFalse(r['repair_arbitration']['applied'])

    def test_active_terminal_never_overridden(self):
        c=self.controller();c.original['terminal_hold_state']['active']=True;r=c.decide(object())
        self.assertEqual(r['decision'],c.original['decision']);self.assertEqual(c.check_calls,[])
        self.assertFalse(r['repair_arbitration']['applied'])

    def test_already_classical_advance_avoids_duplicate_checks(self):
        c=self.controller();c.original['decision']='classical_advance';r=c.decide(object())
        self.assertEqual(r['decision'],'classical_advance');self.assertEqual(c.check_calls,[]);self.assertEqual(c.classical_calls,[])

    def test_unknown_rejected_missing_and_contradictory_checks_cannot_override(self):
        for delta in (dict(passed=False),dict(geometry_passed=False),dict(status='unknown'),dict(geometry_status='unknown'),
            dict(unknown_geometry_states=1),dict(unknown_geometry_states=False),dict(unknown_geometry_states=0.),dict(passed=1)):
            c=self.controller();c.check.update(delta)
            with self.subTest(delta=delta):
                r=c.decide(object());self.assertEqual(r['decision'],c.original['decision']);self.assertEqual(r['executed_arm'],c.original['executed_arm'])
                self.assertFalse(r['repair_arbitration']['selected_classical_priority'])
        self.assertFalse(known_clear(dict(passed=True,status='clear')));self.assertFalse(known_clear(None))

    def test_invalid_and_unbounded_arm_preserve_original(self):
        for command in ([0.]*5,[0.]*7,[True]*6,['0']*6,[float('nan')]*6,[float('inf')]*6,[1.00001]*6):
            c=self.controller();c.command=command
            with self.subTest(command=command):
                r=c.decide(object());self.assertEqual(r['executed_arm'],c.original['executed_arm'])
                self.assertEqual(c.check_calls,[]);self.assertFalse(r['repair_arbitration']['selected_classical_priority'])

    def test_check_and_classical_exceptions_keep_original(self):
        for field in ('check_error','classical_error'):
            c=self.controller();setattr(c,field,RuntimeError('synthetic failure'));r=c.decide(object())
            self.assertEqual(r['decision'],c.original['decision']);self.assertEqual(r['selected_check'],c.original['selected_check'])
            self.assertIn('synthetic failure',r['repair_arbitration']['error'])

    def test_estimator_wrapper_called_once_and_repair_identity_restored(self):
        c=self.controller();features=[0.]*90;r=c.decide_from_features(object(),features,residual_arm=[0.]*6)
        self.assertEqual(c.feature_calls,1);self.assertEqual(c.decide_calls,1);self.assertIs(c.last_features,features)
        self.assertEqual(r['runtime_method_version'],REPAIR_VERSION);self.assertEqual(r['repair_spec'],REPAIR_SPEC)
        self.assertEqual(r['decision'],'classical_advance_priority')

    def test_policy_and_guard_preserve_base_and_copy_specs(self):
        c=self.controller();s=c.policy_spec();self.assertEqual(s['version'],'frozen_policy')
        self.assertEqual(s['classical_first_advance_repair'],REPAIR_SPEC);s['classical_first_advance_repair']['change_scope']='mutated'
        self.assertNotEqual(c.policy_spec()['classical_first_advance_repair']['change_scope'],'mutated')
        self.assertEqual(c.guard_spec(),FrozenStub.guard_spec());self.assertEqual(FrozenStub.policy_spec(),dict(version='frozen_policy',unchanged=True))

    def test_audit_and_selected_checks_do_not_mutate_frozen_return(self):
        c=self.controller();before=copy.deepcopy(c.original);r=c.decide(object())
        r['repair_arbitration']['original_selected_check']['status']='mutated';r['selected_check']['status']='mutated'
        self.assertEqual(c.original,before)
        for field in ('actual_wheel_pose_used','native_success_used','contact_force_used'):
            self.assertFalse(r['repair_arbitration'][field])


if __name__=='__main__':unittest.main()
