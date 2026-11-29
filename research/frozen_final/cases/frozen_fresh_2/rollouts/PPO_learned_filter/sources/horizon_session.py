"""Instance-only 110-control sensitivity harness; original worker files stay frozen.

Reset construction, physics, observations, actions and task success are unchanged.
Only time-limit wrappers, step bounds, done/truncation labels and count validation
are extended. Original100-control task outcomes are retained separately.
"""
from __future__ import annotations
import json
from pathlib import Path

HORIZON=110
HORIZON_VERSION='action_target_110_control_horizon_v1'


def retime_time_limits(env,wrapper_type,horizon=HORIZON):
    """Retime only owned live wrappers, without modifying Gym specs or globals."""
    if type(horizon) is not int or horizon!=HORIZON:
        raise ValueError('This prespecified sensitivity supports exactly 110 controls')
    current=env;changes=[];chain=[]
    while True:
        owned=vars(current).get('_max_episode_steps')
        if owned is not None:
            if type(owned) is not int or owned!=100:
                raise ValueError('Expected the original100-control wrapper before retiming')
            current._max_episode_steps=horizon
            changes.append(dict(class_name=type(current).__module__+'.'+type(current).__name__,
                original_max_episode_steps=owned,max_episode_steps=horizon))
        chain.append(dict(class_name=type(current).__module__+'.'+type(current).__name__,
            max_episode_steps=vars(current).get('_max_episode_steps')))
        if not isinstance(current,wrapper_type):break
        current=current.env
    if not changes:
        raise ValueError('No original100-control time-limit wrapper was found')
    return dict(original_control_horizon=100,control_horizon=horizon,
        modified_instance_time_limits=changes,wrapper_chain=chain,
        global_environment_registration_changed=False,physics_settings_changed=False)


class HorizonSessionMixin:
    """Explicit horizon variants of the frozen worker's frame/step/finalization."""
    def _frame(self,*args,**kwargs):
        frame=super()._frame(*args,**kwargs)
        frame['done']=self.control==HORIZON
        return frame

    def step(self, request_id):
            if self.closed or not self.did_reset or type(request_id) is not int or request_id != self.control+1 or request_id > HORIZON:
                raise RuntimeError("Step request_id must be the next unused integer in 1..110")
            before, batches = self.h.flat(self.observation), self.recorder.batches
            with self.torch.no_grad():
                raw = self.network(self.observation)
                action = self.torch.clamp(raw, self.low, self.high)
            raw_values, action_values = self.h.flat(raw), self.h.flat(action)
            observation, reward, terminated, truncated, info = self.env.step(action)
            if self.recorder.batches-batches != 10:
                raise ValueError("A control did not record exactly ten physics samples")
            self.control, self.observation = request_id, observation
            self.summary.update(controls_completed=self.control, physics_samples=self.recorder.batches)
            term, trunc, success = bool(self.h.scalar(terminated)), bool(self.h.scalar(truncated)), bool(self.h.scalar(info["success"]))
            if trunc != (self.control == HORIZON):
                raise ValueError("Unexpected native truncation timing")
            # Frozen e14 buffer is a 128-row ring; reading last ten rows also handles a control crossing a chunk flush.
            indices = self.torch.arange(self.recorder.batches-10, self.recorder.batches, device=self.base.device) % 128
            window = self.recorder.buffer[indices, 0].detach().cpu().numpy().astype(float, copy=True)
            if window.shape != (10, 27) or not self.np.isfinite(window).all():
                raise ValueError("Invalid owned physics snapshots")
            robot = self.h.robot_state(self.base)
            actors = {name+"_pose_p_qwxyz": window[-1, i*7:(i+1)*7].tolist() for i, name in enumerate(("wheel", "hub", "leg"))}
            self.episode.update(controls_completed=self.control, native_success_once=self.episode["native_success_once"] or success,
                native_success_at_end=success, native_terminated_once=self.episode["native_terminated_once"] or term,
                stop_reason="explicit_110_control_time_limit" if trunc else None)
            self.summary.update(controls_completed=self.control, physics_samples=self.recorder.batches, completed_episodes=int(trunc))
            record = dict(seed=0, episode_id=0, episode_control_step=self.control, control_id=self.control,
                observation_before=before, observation_after=self.h.flat(observation), raw_action=raw_values, action=action_values,
                native_reward=float(self.h.scalar(reward)), native_terminated=term, native_truncated=trunc, native_success=success,
                native_info={k: self.observer.plain(info[k]) for k in self.observer.INFO_KEYS if k in info}, robot_state_after=robot)
            self.trace.write(json.dumps(record, allow_nan=False)+"\n")
            frame = self._frame(info, robot, actors, action_values, window, term, trunc)
            self.rollout.write(json.dumps(frame, allow_nan=False)+"\n")
            if self.control % 10 == 0:
                self.h.save(self.out/"evaluation_summary.json", self.summary)
            return frame

    def close(self, status="complete", error=None):
            if self.closed:
                return self.summary
            self.closed = True
            errors = self.summary["errors"]
            if error is not None:
                errors.append(f"{type(error).__name__}: {error}")
            complete = status == "complete" and self.control == HORIZON and self.summary["completed_episodes"] == 1 and not errors
            final_status = "complete" if complete else "error" if errors or status == "error" else "incomplete"
            if self.env is not None:
                try:
                    self.env.close()
                except BaseException as exc:
                    errors.append(f"Environment close: {type(exc).__name__}: {exc}")
            for stream in (self.trace, self.rollout):
                if stream is not None:
                    stream.close()
            verification = dict(passed=False, errors=[], expected_train_transitions=0, expected_eval_controls=HORIZON,
                expected_total_env_physics_samples=HORIZON*10, roles={})
            if self.manager is not None:
                try:
                    self.manager.finish(final_status, "; ".join(errors) if errors else None)
                    if complete and not errors:
                        role = self.manager._verify_role("evaluation", HORIZON)
                        verification["errors"].extend(role.pop("errors"))
                        verification["roles"]["evaluation"] = role
                        verification["passed"] = not verification["errors"]
                    else:
                        verification["errors"].append("Planned paired execution was not completed successfully")
                    errors.extend(verification["errors"])
                    verification["passed"] = complete and not errors
                    self.manager.verification = verification
                    self.manager.finish("complete" if verification["passed"] else "error", "; ".join(errors) if errors else None)
                except BaseException as exc:
                    errors.append(f"Observer finalization: {type(exc).__name__}: {exc}")
                    verification["passed"] = False
            else:
                errors.append("Observer was not initialized")
            self.summary.update(status="complete" if verification["passed"] else "error" if status == "error" or error is not None else "incomplete",
                errors=errors, verification=verification, physics_samples=getattr(getattr(self, "recorder", None), "batches", 0))
            self.h.save(self.out/"evaluation_summary.json", self.summary)
            return self.summary


def session_factory(project,condition,expected_reset=None):
    from training_reset_session import session_factory as bounded_reset_session
    BaseSession=bounded_reset_session(project,condition,expected_reset)
    class HorizonSession(HorizonSessionMixin,BaseSession):
        def __init__(self,project_dir,reference,output,driver):
            super().__init__(project_dir,reference,output,driver)
            retiming=retime_time_limits(self.env,self.gym.Wrapper)
            metadata=dict(control_horizon=HORIZON,episode_limit=HORIZON,
                horizon_version=HORIZON_VERSION,horizon_sensitivity_version=HORIZON_VERSION,effective_terminal_control_budget=HORIZON,original_control_horizon=100,
                horizon_retiming=retiming,wrapper_chain=retiming['wrapper_chain'],
                horizon_change_scope='Only explicit TimeLimit and worker horizon accounting; frozen task success and control behavior unchanged',
                protocol='110-control development sensitivity; native terminations ignored as before; explicitly retimed truncation at110',
                horizon_session_source_sha256=__import__('hashlib').sha256(Path(__file__).read_bytes()).hexdigest())
            self.metadata.update(metadata);self.summary.update(metadata)
            self._save_metadata()
    return HorizonSession
