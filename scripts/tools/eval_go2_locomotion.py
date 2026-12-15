"""Paired flat-ground command and perturbation benchmark for exported Go2 policies."""

import argparse
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import warp as wp

wp.config.enable_backward = False

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import validate
from isaaclab.utils.math import quat_apply, quat_apply_inverse, yaw_quat

from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli

import robot_lab.tasks  # noqa: F401
from robot_lab.tasks.manager_based.locomotion.velocity.mdp.rod_rewards import _tip_velocity_error

PROFILES = [(0, 0, 0), (0.8, 0, 0), (-0.5, 0, 0), (0, 0.5, 0), (0, 0, 0.8), (0.6, 0, 0.7)]
FORWARD_PROFILES = [(v, 0, 0) for v in (0.2, 0.4, 0.6, 0.8, 1.0)] + [(0.8, 0, 0.15)]
YAW_PROFILES = [(0, 0, w) for w in (-0.8, 0.8, -0.4, 0.4)] + [(0.6, 0, w) for w in (-0.7, 0.7)]
N = 17 * 6 * 2 * 2 * 4


def configure(cfg):
    cfg.scene.num_envs = N
    cfg.seed = 6109
    cfg.episode_length_s = 30.0
    cfg.commands.base_velocity.resampling_time_range = (100.0, 100.0)
    cfg.commands.base_velocity.rel_standing_envs = 0.0
    cfg.commands.base_velocity.debug_vis = False
    cfg.events.randomize_push_robot = None
    cfg.events.randomize_apply_external_force_torque = None
    cfg.events.randomize_reset_base.params.update(pose_range={}, velocity_range={})
    cfg.events.randomize_reset_joints.params.update(position_range=(1.0, 1.0), velocity_range=(0.0, 0.0))
    cfg.terminations.illegal_contact = None
    cfg.curriculum.contact_termination = None


@torch.inference_mode()
def rollout(u, policy_path, output, with_rod, profiles, reset_seed, full_trial):
    robot = u.scene["robot"]
    d = robot.data
    device = u.device
    assert abs(u.step_dt - 0.02) < 1e-6
    i = torch.arange(N, device=device)
    profile = i % 6
    sign = (i // 6 % 2) * 2 - 1
    strong = i // 12 % 2
    commands = torch.tensor(profiles, dtype=torch.float32, device=device)[profile]
    rod = SceneEntityCfg("robot", body_names="back_rod")
    if with_rod:
        rod.resolve(u.scene)
    actor = torch.jit.load(str(policy_path), map_location=device).eval()
    obs, _ = u.reset(seed=reset_seed)
    assert list(u.observation_manager.active_terms["policy"]) == [
        "base_ang_vel",
        "projected_gravity",
        "velocity_commands",
        "joint_pos",
        "joint_vel",
        "actions",
    ]
    assert obs["policy"].shape == (N, 45)
    command = u.command_manager.get_command("base_velocity")
    length = (2 * d.body_com_pos_b.torch[:, rod.body_ids[0], 2]).clone() if with_rod else torch.zeros(N, device=device)
    if with_rod:
        for group in length.reshape(17, -1):
            assert (group - group[0]).abs().max() < 1e-4
        assert torch.unique(length.round(decimals=4)).numel() >= 15
    history = []
    for k in range(500 if full_trial else 250):
        if k in (0, 50, 400):
            command.copy_(commands if k == 50 else torch.zeros_like(commands))
            obs["policy"][:, 6:9] = command
        if k == 250:
            heading = yaw_quat(d.root_link_quat_w.torch)
            linear = torch.zeros_like(commands)
            angular = torch.zeros_like(commands)
            linear[:, 1] = sign * (0.6 + 0.4 * strong)
            angular[:, 0] = -sign * (1.0 + strong)
            delta = torch.cat((quat_apply(heading, linear), quat_apply(heading, angular)), dim=1)
            robot.write_root_velocity_to_sim_index(root_velocity=d.root_com_vel_w.torch.clone() + delta)
            obs = u.observation_manager.compute()
        expected = commands if 50 <= k < 400 else torch.zeros_like(commands)
        if k in (1, 100, 249, 251, 499):
            torch.testing.assert_close(command, expected)
            torch.testing.assert_close(obs["policy"][:, 6:9], expected)
        action = actor(obs["policy"]).clamp(-10, 10)
        obs, _, term, trunc, _ = u.step(action)
        if (term | trunc).any():
            raise RuntimeError(f"Unexpected autoreset at step {k}")
        heading = yaw_quat(d.root_link_quat_w.torch)
        base = quat_apply_inverse(heading, d.root_link_lin_vel_w.torch)[:, :2] - expected[:, :2]
        yaw_error = d.root_link_ang_vel_w.torch[:, 2] - expected[:, 2]
        if with_rod:
            tip_world = _tip_velocity_error(u, rod, "base_velocity")
            tip = quat_apply_inverse(heading, torch.nn.functional.pad(tip_world, (0, 1)))[:, :2]
        else:
            tip = base
        tilt = torch.rad2deg(torch.acos((-d.projected_gravity_b.torch[:, 2]).clamp(-1, 1)))
        height = d.root_link_pos_w.torch[:, 2] - u.scene.env_origins[:, 2]
        history.append(torch.stack([*base.unbind(1), *tip.unbind(1), yaw_error, tilt, height], dim=1))
    values = torch.stack(history).cpu().numpy()
    assert np.isfinite(values).all()
    np.savez_compressed(
        output,
        values=values,
        profile=profile.cpu().numpy(),
        strong=strong.cpu().numpy(),
        direction=sign.cpu().numpy(),
        length=length.cpu().numpy(),
        commands=np.asarray(profiles),
    )
    print(f"Saved {output} {values.shape}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True)
    parser.add_argument("--policy", type=Path, required=True, nargs="+")
    sweeps = parser.add_mutually_exclusive_group()
    sweeps.add_argument("--forward-sweep", action="store_true")
    sweeps.add_argument("--yaw-sweep", action="store_true")
    parser.add_argument("--seed-offset", type=int, default=0)
    parser.add_argument("--rod-seed", type=int, help="Resample the 16 non-nominal rod geometries.")
    parser.add_argument("--output", type=Path, required=True)
    add_launcher_args(parser)
    args, hydra = setup_preset_cli(parser, sys.argv[1:])
    sys.argv = [sys.argv[0], *hydra]
    cfg, _ = resolve_task_config(args.task, "")
    configure(cfg)
    if args.rod_seed is not None:
        from robot_lab.assets.go2_rod import rod_dimensions, rod_urdf
        from robot_lab.assets.unitree import UNITREE_GO2_CFG

        dimensions = rod_dimensions(args.rod_seed)
        for asset, dims in zip(cfg.scene.robot.spawn.assets_cfg, dimensions, strict=True):
            asset.asset_path = str(rod_urdf(Path(UNITREE_GO2_CFG.spawn.asset_path), *dims))
        np.savetxt(args.output.with_suffix(".rods.csv"), dimensions, delimiter=",",
                   header="length_m,mass_kg,mount_x_m,mount_y_m", comments="")
    profiles, reset_seed = PROFILES, 76321
    if args.forward_sweep:
        profiles, cfg.seed, reset_seed = FORWARD_PROFILES, 3219, 12519
    elif args.yaw_sweep:
        profiles, cfg.seed, reset_seed = YAW_PROFILES, 9051, 41693
    cfg.seed += args.seed_offset
    reset_seed += args.seed_offset
    args.device = cfg.sim.device
    validate(cfg)
    with launch_simulation(cfg, args):
        env = gym.make(args.task, cfg=cfg)
        try:
            for index, path in enumerate(args.policy):
                output = args.output if len(args.policy) == 1 else args.output.with_stem(f"{args.output.stem}_{index}")
                rollout(env.unwrapped, path, output, "NoRod" not in args.task, profiles, reset_seed, profiles is PROFILES)
        finally:
            env.close()
