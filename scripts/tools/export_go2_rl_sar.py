"""Export a Go2 RSL-RL checkpoint as an rl_sar policy folder: policy.onnx, policy.pt, config.yaml, export_receipt.json.

policy.onnx and policy.pt hold the raw network with its observation normalizer, as play exports it; the ONNX is written
at opset 17 / IR 8 so the Go2's onboard onnxruntime 1.16.3 can load it (play's own export is IR 10). A paced policy
(PacedJointPositionAction) gets paced_action_alpha and paced_action_command_threshold in config.yaml, and rl_sar
applies that smoothing (RL::ApplyActionFilter). Runs on CPU without Isaac Sim.

--symmetric exports (pi(o) + M pi(M o)) / 2 (agents/go2_symmetry.py SymmetricActor) in both files: an exactly
left-right symmetric network, so a straight command has no steady turn. The smoothing stays in rl_sar as before.

    python scripts/tools/export_go2_rl_sar.py CHECKPOINT --rl-sar-root ~/projects/rl_sar [--symmetric]
"""

import argparse
import hashlib
import json
import re
from pathlib import Path
from types import SimpleNamespace

import onnx
import torch
import yaml
from rsl_rl.models import MLPModel
from rsl_rl.runners import OnPolicyRunner
from tensordict import TensorDict

# Policy observation terms in order, with their rl_sar names.
OBS_LAYOUT = (("base_ang_vel", "ang_vel"), ("projected_gravity", "gravity_vec"), ("velocity_commands", "commands"),
              ("joint_pos", "dof_pos"), ("joint_vel", "dof_vel"), ("actions", "actions"))
PACED_THRESHOLD = .05  # paced_action default; runs before the command_threshold field used it
ONNX_ATOL, ONNX_RTOL = 3e-5, 1e-5
MAX_IR_VERSION = 9  # onnxruntime 1.16.x, the Go2 onboard runtime


def per_joint(table, joints: list[str], what: str) -> list[float]:
    """Resolve an Isaac Lab {regex: value} table (or a scalar) to one value per joint."""
    if not isinstance(table, dict):
        return [float(table)] * len(joints)
    values = []
    for joint in joints:
        hits = [float(v) for k, v in table.items() if re.fullmatch(k, joint)]
        if len(hits) != 1:
            raise ValueError(f"{what}: expected one match for {joint}, got {hits}")
        values.append(hits[0])
    return values


def rl_sar_config(env: dict, clip: float) -> tuple[dict, list[str]]:
    """Translate the training env.yaml into an rl_sar config entry; reject what rl_sar cannot reproduce."""
    action = env["actions"]["joint_pos"]
    joints = list(action["joint_names"])
    if action["preserve_order"] != "true" or action["use_default_offset"] != "true" or len(joints) != 12:
        raise ValueError("Expected 12 action joints in preserved order around the default pose")
    policy = env["observations"]["policy"]
    terms = {k: v for k, v in policy.items() if isinstance(v, dict) and "func" in v}
    if list(terms) != [k for k, _ in OBS_LAYOUT] or policy["history_length"] != "null":
        raise ValueError(f"Unexpected policy observation layout: {list(terms)}")
    scale = {k: float(v["scale"]) if v["scale"] != "null" else 1. for k, v in terms.items()}
    if {tuple(v["clip"]) for v in terms.values()} != {("-100.0", "100.0")}:
        raise ValueError("rl_sar applies one observation clip; expected +-100 on every term")
    if scale["projected_gravity"] != 1. or scale["actions"] != 1.:
        raise ValueError("rl_sar does not scale gravity or the last action")
    if terms["joint_pos"]["func"].split(":")[-1] not in ("joint_pos_rel", "joint_pos_biased"):
        raise ValueError("Joint positions must be relative to the default pose")
    if terms["joint_vel"]["func"].split(":")[-1] != "joint_vel_rel":
        raise ValueError("Joint velocities must be relative")
    if terms["actions"]["func"].split(":")[-1] != "last_action":
        raise ValueError("The last observation term must be the last action")
    robot = env["scene"]["robot"]
    groups = robot["actuators"]
    # rod_mount is the simulated clamp spring of the hinged rod (RodWobble): passive, training-only.
    if "legs" not in groups or set(groups) - {"legs", "rod_mount"}:
        raise ValueError(f"Expected a legs actuator group and at most the rod_mount spring, got {list(groups)}")
    if "rod_mount" in groups and not groups["rod_mount"]["class_type"].endswith(":ImplicitActuator"):
        raise ValueError("rod_mount must be the passive implicit spring")
    group = groups["legs"]
    # A delayed ideal PD is the same controller; its lag is training-only, the robot brings its own.
    if (not group["class_type"].endswith((":IdealPDActuator", ":DelayedPDActuator"))
            or group["joint_names_expr"] not in ([".*"], [".*_(hip|thigh|calf)_joint"])):
        raise ValueError("rl_sar reproduces only an ideal PD actuator over the 12 leg joints")
    effort = group["effort_limit"] if group["effort_limit"] != "null" else group["actuator_effort_limit"]
    cfg = dict(
        model_name="policy.onnx", num_observations=45, observations=[name for _, name in OBS_LAYOUT],
        observations_history=[], observations_history_priority="time", default_commands=[0.] * 3,
        clip_obs=100., clip_actions_lower=[-clip] * 12, clip_actions_upper=[clip] * 12, num_of_dofs=12,
        wheel_indices=[], action_scale=[float(action["scale"])] * 12,
        default_dof_pos=per_joint(robot["init_state"]["joint_pos"], joints, "joint_pos"),
        joint_mapping=list(range(12)),
        rl_kp=per_joint(group["stiffness"], joints, "stiffness"),
        rl_kd=per_joint(group["damping"], joints, "damping"),
        torque_limits=per_joint(effort, joints, "effort"),
        lin_vel_scale=2.0,  # unused (no linear velocity input), kept for the rl_sar schema
        ang_vel_scale=scale["base_ang_vel"], dof_pos_scale=scale["joint_pos"], dof_vel_scale=scale["joint_vel"],
        commands_scale=[scale["velocity_commands"]] * 3)
    if action["class_type"].endswith(":PacedJointPositionAction"):
        cfg.update(paced_action_alpha=float(action["alpha"]),
                   paced_action_command_threshold=float(action.get("command_threshold", PACED_THRESHOLD)))
    elif not action["class_type"].endswith(":JointPositionAction"):
        raise ValueError(f"Unsupported action term {action['class_type']}")
    return cfg, joints


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def onnx_runner(path: Path):
    try:
        import onnxruntime as ort
    except ImportError:
        from onnx.reference import ReferenceEvaluator
        evaluator = ReferenceEvaluator(str(path))
        return (lambda x: evaluator.run(None, {"obs": x})[0]), f"onnx.reference {onnx.__version__}"
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return (lambda x: session.run(None, {"obs": x})[0]), f"onnxruntime {ort.__version__}"


def export(checkpoint: Path, out: Path, symmetric: bool = False) -> None:
    params = checkpoint.parent / "params"
    runner_cfg = yaml.full_load((params / "agent.yaml").read_text())
    env = yaml.load((params / "env.yaml").read_text(), Loader=yaml.BaseLoader)
    actor_cfg = dict(runner_cfg["actor"])
    if actor_cfg.pop("class_name") != "MLPModel":
        raise ValueError("Expected a Go2 MLP actor")
    cfg, joints = rl_sar_config(env, float(runner_cfg["clip_actions"]))
    x = torch.randn(128, 45, generator=torch.Generator().manual_seed(45))
    actor = MLPModel(TensorDict({"policy": x}, batch_size=[len(x)]), {"actor": ["policy"]}, "actor", 12, **actor_cfg)
    actor.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["actor_state_dict"])
    actor.eval()

    out.mkdir(parents=True, exist_ok=True)
    # policy.onnx is play's network wrapper (as_onnx), but play's dynamo export is IR 10, which the Go2's onboard
    # onnxruntime 1.16.3 refuses (max IR 9). The TorchScript exporter at opset 17 gives IR 8, like every onboard policy.
    wrapper = actor.as_onnx(verbose=False).to("cpu").eval()
    onnx_model = wrapper
    if symmetric:
        from robot_lab.tasks.manager_based.locomotion.velocity.config.quadruped.unitree_go2.agents.go2_symmetry import (
            SymmetricActor,
        )
        torch.jit.script(SymmetricActor(actor.as_jit()).eval()).save(str(out / "policy.pt"))
        onnx_model = SymmetricActor(wrapper).eval()  # batch 1 in, batch 2 through the network, batch 1 out
        mirror = SymmetricActor(torch.nn.Identity())
    else:
        # policy.pt is exactly what play writes; it only uses runner.alg.get_policy().
        runner = SimpleNamespace(alg=SimpleNamespace(get_policy=lambda: actor))
        OnPolicyRunner.export_policy_to_jit(runner, str(out), "policy.pt")
    torch.onnx.export(onnx_model, wrapper.get_dummy_inputs(), str(out / "policy.onnx"), export_params=True,
                      opset_version=17, input_names=wrapper.input_names, output_names=wrapper.output_names,
                      dynamo=False)
    model = onnx.load(str(out / "policy.onnx"))
    onnx.checker.check_model(model, full_check=True)
    if model.ir_version > MAX_IR_VERSION:
        raise ValueError(f"policy.onnx has IR {model.ir_version}; onboard onnxruntime 1.16.3 reads IR <= {MAX_IR_VERSION}")

    with torch.inference_mode():
        expected = actor(TensorDict({"policy": x}, batch_size=[len(x)]))
        if symmetric:  # the same average, from the unscripted actor
            mirrored = actor(TensorDict({"policy": x[:, mirror.obs_perm] * mirror.obs_sign}, batch_size=[len(x)]))
            expected = 0.5 * (expected + mirrored[:, mirror.act_perm] * mirror.act_sign)
        jit_err = (torch.jit.load(str(out / "policy.pt"))(x) - expected).abs().max().item()
    run, runtime = onnx_runner(out / "policy.onnx")
    got = torch.cat([torch.from_numpy(run(row[None].numpy())) for row in x])
    torch.testing.assert_close(got, expected, atol=ONNX_ATOL, rtol=ONNX_RTOL)
    torch.testing.assert_close(jit_err, 0., atol=1e-6, rtol=0.)
    onnx_err = (got - expected).abs().max().item()

    name = out.name
    with (out / "config.yaml").open("w") as f:
        f.write("# Generated by robot_lab scripts/tools/export_go2_rl_sar.py\n")
        yaml.safe_dump({f"go2/{name}": cfg}, f, sort_keys=False)
    norm = actor.obs_normalizer if actor.obs_normalization else None
    receipt = dict(
        checkpoint=str(checkpoint.resolve()), checkpoint_sha256=sha256(checkpoint),
        checkpoint_iteration=int(re.search(r"model_(\d+)\.pt$", checkpoint.name).group(1)),
        training_seed=runner_cfg["seed"], experiment=runner_cfg["experiment_name"],
        env_snapshot_sha256=sha256(params / "env.yaml"), torch_version=torch.__version__, legacy=False,
        observations=45, actions=12, joint_names=joints, policy_dt=float(env["sim"]["dt"]) * int(env["decimation"]),
        normalization_embedded=norm is not None, normalizer_epsilon=float(norm.eps) if norm is not None else None,
        normalizer_count=int(norm.count) if norm is not None else None,
        symmetric=symmetric,
        paced_action_in_model=False, paced_action_in_config="paced_action_alpha" in cfg,
        paced_action_command_threshold=cfg.get("paced_action_command_threshold"),
        training_actuation_delay_ms=training_delay_ms(env),
        training_rod_mount=training_rod_mount(env),
        onnx_atol=ONNX_ATOL, onnx_rtol=ONNX_RTOL, max_target_error_rad=onnx_err * cfg["action_scale"][0],
        parity_samples=len(x), parity_runtime=runtime, jit_max_abs_error=jit_err, onnx_max_abs_error=onnx_err,
        files={p: sha256(out / p) for p in ("policy.pt", "policy.onnx", "config.yaml")})
    (out / "export_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"{out}: {runtime} max |onnx - torch| = {onnx_err:.2e}, jit {jit_err:.1e}")


def training_delay_ms(env):
    """Joint-command lags the run drew per robot (ms), or [0] when it trained without delay."""
    event = (env.get("events") or {}).get("action_delay")
    if not event:
        return [0.]
    dt_ms = float(env["sim"]["dt"]) * 1000
    return [round(float(steps) * dt_ms, 3) for steps in event["params"]["delay_steps"]]


def training_rod_mount(env):
    """Spring and damper ranges of the hinged rod mount, or "welded"."""
    event = (env.get("events") or {}).get("rod_mount_gains")
    if not event:
        return "welded"
    params = event["params"]
    return {"stiffness_nm_per_rad": [float(x) for x in params["stiffness_distribution_params"]],
            "damping_nms_per_rad": [float(x) for x in params["damping_distribution_params"]],
            "distribution": params["distribution"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path)
    where = parser.add_mutually_exclusive_group(required=True)
    where.add_argument("--rl-sar-root", type=Path, help="Write to RL_SAR_ROOT/policy/go2/NAME")
    where.add_argument("--output", type=Path, help="Write to this folder; its name becomes the config key")
    parser.add_argument("--name", help="Folder and config name (default robot_lab_go2_<experiment>[_sym]_s<seed>)")
    parser.add_argument("--symmetric", action="store_true", help="export (pi(o) + M pi(M o)) / 2, see the docstring")
    args = parser.parse_args()
    if args.output is not None:
        target = args.output
    else:
        agent = yaml.full_load((args.checkpoint.parent / "params" / "agent.yaml").read_text())
        name = args.name or (f"robot_lab_go2_{agent['experiment_name'].removeprefix('unitree_go2_')}"
                             f"{'_sym' if args.symmetric else ''}_s{agent['seed']}")
        target = args.rl_sar_root / "policy" / "go2" / name
    export(args.checkpoint, target, args.symmetric)
