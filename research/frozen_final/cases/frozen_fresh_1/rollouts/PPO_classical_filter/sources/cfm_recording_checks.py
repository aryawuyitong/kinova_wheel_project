"""CFM execution-log validation adapted from the frozen paired recorder checks."""
from pathlib import Path
import numpy as np
from run_runtime_baseline import CHECKPOINT_SHA256,NUMERIC_ATOL,digest,read,require,rows,vector
from run_validation_case import COMPONENT_SHA,causal_features

def load_cfm_recording(folder, variant, protocol, condition):
    import numpy as np
    config, summary = read(folder/"run_config.json"), read(folder/"evaluation_summary.json")
    require(config["runtime_variant"] == variant and config["actor_input_mode"] == "native_TCP"
            and config["privileged_wheel_pose_used"] is False and config["extra_actor_observations"] is False
            and config["checkpoint_sha256"] == CHECKPOINT_SHA256 and config["seeds"] == [0]
            and config["reset_mode"] == "explicit_mount_pose"
            and config["reset_override_options"] == {"mount_pose":condition["mount_pose"]}
            and config["training_condition"] == condition
            and config["validation_condition"] == condition
            and config["learned_component_checkpoint_sha256"] == COMPONENT_SHA and config["control_horizon"] == 100
            and config["warmup_controls"] == 0 and config["reward_changes"] is False
            and config["runtime_calibration_sha256"] == protocol["calibration_sha256"],
            f"Runtime protocol differs: {variant}")
    require(summary["status"] == "complete" and summary["verification"]["passed"]
            and not summary["errors"] and summary["controls_completed"] == 100
            and summary["completed_episodes"] == 1 and summary["physics_samples"] == 1000,
            f"Recording is incomplete: {variant}")
    frames = [r for r in rows(folder/"rollout.jsonl") if r.get("event") == "frame"]
    trace, decisions, actors = (rows(folder/name) for name in ("action_state_trace.jsonl", "filter_actions.jsonl", "actor_inputs.jsonl"))
    require([r["step"] for r in frames] == list(range(101))
            and [r["control_id"] for r in trace] == list(range(1,101))
            and [r["control"] for r in decisions] == [r["control"] for r in actors] == list(range(1,101)),
            f"Invalid state/action sequence: {variant}")
    observed = rows(folder/"measurements/evaluation/controls.jsonl")
    require([r["control_id"] for r in observed] == list(range(1,101)), "Invalid observed control sequence")
    previous = [0.] * 6
    for i, (t, decision, actor, control) in enumerate(zip(trace, decisions, actors, observed)):
        before, after = frames[i], frames[i+1]
        require(t["observation_before"] == before["observation"] and t["observation_after"] == after["observation"],
                "Pre-action observation timing differs")
        require(actor["input_unchanged"] is True and actor["actor_input"] == actor["environment_observation"] == t["observation_before"],
                "CFM actor did not receive the native TCP observation")
        require(decision["native_actor_input"] == actor["actor_input"]
                and t["action"] == after["action"] == decision["ppo_proposal"], "CFM proposal binding differs")
        applied = np.asarray(control["action_at_wrapper"], dtype=float).reshape(-1)
        require(np.array_equal(np.asarray(decision["executed_action"]), applied), "Executed command differs from observer")
        packet = decision["runtime_observation"]
        require(set(packet) == {"tcp_world_p_qwxyz", "joint_positions", "previous_arm", "ppo_arm"}
                and packet["tcp_world_p_qwxyz"] == before["tcp_pose_p_qwxyz"]
                and packet["joint_positions"] == before["joint_positions"]
                and packet["previous_arm"] == previous and packet["ppo_arm"] == t["action"][:6],
                "Runtime input field/timing/history contract differs")
        require(np.allclose(decision["executed_arm"], applied[:6], atol=1e-7, rtol=0)
                and applied[6] == decision["ppo_proposal"][6], "Arm or gripper execution convention differs")
        if variant == "CFM_only":
            require(np.array_equal(applied, np.asarray(decision["ppo_proposal"])), "Unfiltered native CFM was changed")
        previous = applied[:6].tolist()
    folder_measurements = folder/"measurements/evaluation"
    manifest = read(folder_measurements/"manifest.json")
    require(manifest["closed"] and not manifest["errors"]
            and (manifest["num_envs"],manifest["sim_freq"],manifest["control_freq"],manifest["physics_batches"],manifest["control_calls"]) == (1,200,20,1000,100),
            "Invalid physics coverage")
    require(manifest["channels"][21:] == [f"{pair}_force_{axis}_N" for pair in ("hub","leg") for axis in "xyz"],
            "Unexpected force channel order")
    chunks, cursor = [], 1
    for item in manifest["chunks"]:
        name = item["file"]
        path = folder_measurements/name
        require(Path(name).name == name and digest(path) == item["sha256"], "Physics chunk hash/path differs")
        array = np.load(path, allow_pickle=False)
        require(array.shape == (item["batches"],1,27) and np.isfinite(array).all()
                and item["start_physics_batch"] == cursor
                and item["end_physics_batch"] == cursor+len(array)-1, "Physics chunk content/order differs")
        chunks.append(array[:,0,:])
        cursor += len(array)
    require(cursor == 1001, "Expected exactly1000 physics samples")
    raw = np.concatenate(chunks).astype(float)
    resets = rows(folder_measurements/"resets.jsonl")
    require(len(resets) == 1, "Expected one reset")
    reset = np.asarray(resets[0]["poses_p_qwxyz"][0], dtype=float)
    require(reset.shape == (21,) and np.isfinite(reset).all(), "Invalid reset geometry")
    for index, name in enumerate(("wheel","hub","leg")):
        key = name+"_pose_p_qwxyz"
        require(np.allclose(frames[0][key],reset[7*index:7*(index+1)],rtol=0,atol=NUMERIC_ATOL)
                and np.array_equal(np.asarray([r[key] for r in frames[1:]]),raw[9::10,7*index:7*(index+1)]),
                "Evaluation object poses differ from measured physics")
    for i,decision in enumerate(decisions):
        expected = causal_features([f['observation'] for f in frames[:i+1]],
            [f['joint_positions'] for f in frames[:i+1]],
            [r['executed_action'][:6] for r in decisions[:i]],decision['ppo_proposal'][:6])
        require(np.array_equal(np.asarray(decision['runtime_features_90'],dtype=np.float32),expected),
                'Causal online features differ from own executed-command history')
        residual = decision['learned_residual_arm']
        require((residual is not None) == (variant == 'CFM_frozen_filter'),'Learned inference leaked into another variant')
        if residual is not None:
            residual = np.asarray(vector(residual,6,'logged residual'))
            if decision['decision']=='learned_candidate':
                require(decision['candidate_checks']['learned_candidate']['passed'] is True
                        and np.allclose(np.clip(np.asarray(decision['ppo_proposal'][:6])+residual,-1,1),
                                        decision['executed_action'][:6],rtol=0,atol=1e-7),
                        'Executed learned candidate was not the checked clipped correction')
    return (config, frames, raw, reset), decisions

