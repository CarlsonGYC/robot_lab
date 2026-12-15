"""Export a Go2 RSL-RL actor checkpoint as a 45-input, 12-output TorchScript policy."""

import argparse
from pathlib import Path

import torch
import yaml
from rsl_rl.models import MLPModel
from tensordict import TensorDict


def export(checkpoint: Path, output: Path, symmetric: bool = False) -> None:
    with (checkpoint.parent / "params" / "agent.yaml").open() as f:
        runner_cfg = yaml.full_load(f)
    actor_cfg = runner_cfg["actor"]
    if actor_cfg.pop("class_name") != "MLPModel":
        raise ValueError("Expected a Go2 MLP actor")
    samples = torch.randn(16, 45, generator=torch.Generator().manual_seed(44))
    obs = TensorDict({"policy": samples}, batch_size=[len(samples)])
    actor = MLPModel(obs, {"actor": ["policy"]}, "actor", 12, **actor_cfg).eval()
    actor.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["actor_state_dict"])
    model = actor.as_jit().eval()
    if symmetric:
        from robot_lab.tasks.manager_based.locomotion.velocity.config.quadruped.unitree_go2.agents.go2_symmetry import (
            SymmetricActor,
        )
        model = sym = SymmetricActor(model).eval()
        reference = actor

        def actor(o):  # the expected output below: the same average, computed from the unscripted actor
            x = o["policy"]
            mirrored = TensorDict({"policy": x[:, sym.obs_perm] * sym.obs_sign}, batch_size=o.batch_size)
            return 0.5 * (reference(o) + reference(mirrored)[:, sym.act_perm] * sym.act_sign)
    params = checkpoint.parent / "params" / "env.yaml"
    action = {}
    if params.exists():
        with params.open() as f:
            action = yaml.load(f, Loader=yaml.BaseLoader).get("actions", {}).get("joint_pos", {})
    filtered = action.get("class_type", "").endswith(":PacedJointPositionAction")
    if runner_cfg.get("experiment_name") in ("unitree_go2_rod_slow", "unitree_go2_rod_upright", "unitree_go2_rod_straight",
                                                "unitree_go2_rod_knee", "unitree_go2_rod_knee_firm",
                                                "unitree_go2_rod_shank", "unitree_go2_rod_shank_firm",
                                                "unitree_go2_rod_delay", "unitree_go2_rod_delay_wide", "unitree_go2_rod_reach",
                                                "unitree_go2_rod_reach_track", "unitree_go2_rod_reach_track3",
                                                "unitree_go2_rod_reach_track_rod_only", "unitree_go2_rod_wobble",
                                                "unitree_go2_rod_wobble_mirror") and not filtered:
        raise ValueError("The paced action export requires the matching env.yaml")
    if filtered:
        from robot_lab.tasks.manager_based.locomotion.velocity.mdp.paced_actions import PacedActionExport
        threshold = float(action.get("command_threshold", .05))  # older runs predate the field
        model = PacedActionExport(model, float(action["alpha"]), float(runner_cfg["clip_actions"]), threshold)
    policy = torch.jit.script(model.eval())
    with torch.inference_mode():
        expected = actor(obs)
        if filtered:
            raw = expected.clamp(-model.clip, model.clip)
            moving = samples[:, 6:9].abs().amax(dim=-1, keepdim=True) > model.threshold
            expected = torch.where(moving, torch.lerp(samples[:, 33:45], raw, model.alpha), raw)
        torch.testing.assert_close(policy(samples), expected)
    output.parent.mkdir(parents=True, exist_ok=True)
    policy.save(str(output))
    print(f"Exported {checkpoint} to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--symmetric", action="store_true", help="export (pi(o) + M pi(M o)) / 2 (agents/go2_symmetry.py)")
    args = parser.parse_args()
    name = "policy_symmetric.pt" if args.symmetric else "policy.pt"
    export(args.checkpoint, args.output or args.checkpoint.parent / "exported" / name, args.symmetric)
