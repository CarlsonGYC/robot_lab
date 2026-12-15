"""Heading drift in the training simulator: fixed forward commands with the task's randomization.

Loads an rsl_rl checkpoint for --task, walks 300 robots (100 per speed, interleaved; 32% stand-ins without the rod,
told apart by the rod's mass) straight for 12 s with pushes off, and prints the heading change over the last 10 s
per speed and plant. --symmetric averages the policy with its mirror image, a(o) = (pi(o) + M pi(M o)) / 2. It also prints
the rod hinge's motion (RodWobble) and checks that the mirror (agents/go2_symmetry.py) is an involution on live
observations. --off disables gain, encoder-bias or mass randomization to find where a spread comes from.

Spawned variants fill contiguous blocks of worlds (the last 32% are stubs), not every 25th world. Before
2026-12-12 this script assumed the latter and grouped speeds in blocks, so 0.3 and 0.6 m/s were all rod robots
and 1.0 m/s was nearly all stubs, whatever the labels said. Numbers below predate that fix:
2026-12-11, 51040 on RodReachTrack, 1.0 m/s: mean +31 deg, 10th-90th percentile -38..+106; gains off
-4..+60; gains, bias and mass off +17..+38. On RodWobble (gains 0.8-1.25): +28 deg, -17..+72.

    eval_go2_heading_isaac.py --task RobotLab-Isaac-Velocity-Flat-Unitree-Go2-RodWobble-v0 \
        --checkpoint MODEL.pt --viz none physics=newton_mjwarp
"""
import argparse, sys
import gymnasium as gym, numpy as np, torch, warp as wp
wp.config.enable_backward = False
from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.utils import validate
from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, create_rsl_rl_runner, handle_deprecated_rsl_rl_cfg
from isaaclab_rl.rsl_rl.utils import check_rsl_rl_version
import robot_lab.tasks  # noqa
from robot_lab.tasks.manager_based.locomotion.velocity.config.quadruped.unitree_go2.agents.go2_symmetry import mirror

p = argparse.ArgumentParser()
p.add_argument("--task", required=True); p.add_argument("--checkpoint", required=True)
p.add_argument("--speed", type=float, nargs="+", default=[0.3, 0.6, 1.0])
p.add_argument("--off", nargs="*", default=[], choices=["gains", "bias", "mass", "rodpos"])
p.add_argument("--symmetric", action="store_true", help="evaluate (pi(o) + M pi(M o)) / 2")
add_launcher_args(p)
args, hydra = setup_preset_cli(p, sys.argv[1:]); sys.argv = [sys.argv[0], *hydra]
cfg, agent = resolve_task_config(args.task, "rsl_rl_cfg_entry_point")
n_per = 25 * 4
cfg.scene.num_envs = n_per * len(args.speed)
cfg.seed = 515
cfg.episode_length_s = 30.0
c = cfg.commands.base_velocity
c.resampling_time_range = (100.0, 100.0); c.rel_standing_envs = 0.0; c.debug_vis = False
cfg.events.randomize_push_robot = None
cfg.events.randomize_apply_external_force_torque = None
cfg.terminations.illegal_contact = None
cfg.curriculum.contact_termination = None
if "gains" in args.off: cfg.events.randomize_actuator_gains = None
if "mass" in args.off:
    cfg.events.randomize_rigid_body_mass_base = None; cfg.events.randomize_rigid_body_mass_others = None
    cfg.events.randomize_com_positions = None
print("DR off:", args.off)
args.device = cfg.sim.device
validate(cfg)
with launch_simulation(cfg, args):
    env = RslRlVecEnvWrapper(gym.make(args.task, cfg=cfg), clip_actions=agent.clip_actions)
    agent = handle_deprecated_rsl_rl_cfg(agent, check_rsl_rl_version())
    agent.device = cfg.sim.device
    runner = create_rsl_rl_runner(env, agent, log_dir=None)
    runner.load(args.checkpoint, map_location=cfg.sim.device)
    policy = runner.get_inference_policy(device=cfg.sim.device)
    if args.symmetric:
        base_policy = policy

        def policy(o):
            n = o.batch_size[0]
            both = base_policy(mirror(env, obs=o)[0])
            return 0.5 * (both[:n] + mirror(env, actions=both[n:])[1][n:])
    u = env.unwrapped
    robot = u.scene["robot"]
    names = list(robot.joint_names)
    print("joints", len(names), names[-4:], "actions", u.action_manager.total_action_dim,
          {g: tuple(t.shape) for g, t in env.get_observations().items()})
    speeds = torch.tensor(args.speed, device=u.device)[torch.arange(u.num_envs, device=u.device) % len(args.speed)]
    stub = robot.data.body_mass.torch[:, list(robot.body_names).index("back_rod")] < 0.05
    print("stub worlds per speed:", [int((stub & (speeds == s)).sum()) for s in args.speed])
    hinge = [names.index(j) for j in ("rod_roll_joint", "rod_pitch_joint") if j in names]
    if hinge:
        k = robot.data.joint_stiffness.torch[:, hinge]
        print("hinge stiffness range", k.min().item(), k.max().item(), "damping", robot.data.joint_damping.torch[:, hinge].min().item(), robot.data.joint_damping.torch[:, hinge].max().item())
    obs = env.get_observations()
    if "bias" in args.off:
        u._r8_encoder_bias.zero_(); obs = u.observation_manager.compute()
    cmd = u.command_manager.get_command("base_velocity")
    heading0 = None; hinge_abs = []; alive = torch.ones(u.num_envs, dtype=torch.bool, device=u.device)
    with torch.inference_mode():
        for k in range(600):
            cmd.zero_(); cmd[:, 0] = speeds
            obs["policy"][:, 6:9] = cmd
            if k == 300:
                twice, _ = mirror(env, obs=mirror(env, obs=obs)[0][u.num_envs:])
                err = max((twice[u.num_envs:][g] - obs[g]).abs().max().item() for g in obs.keys())
                print("mirror involution max error", err)
            obs, _, dones, _ = env.step(policy(obs))
            alive &= ~dones.bool()
            if k == 99:
                heading0 = robot.data.heading_w.torch.clone()
            if k >= 100 and hinge:
                hinge_abs.append(robot.data.joint_pos.torch[:, hinge].abs())
    turn = torch.rad2deg(torch.atan2(torch.sin(robot.data.heading_w.torch - heading0), torch.cos(robot.data.heading_w.torch - heading0)))
    print(f"{args.task.split('-')[-2]} off={args.off} symmetric={args.symmetric}  heading change over 10 s (deg), after 2 s settle; alive {alive.float().mean():.3f}")
    for s in args.speed:
        for label, mask in (("rod", ~stub), ("no rod", stub)):
            m = (speeds == s) & mask & alive
            t = turn[m].cpu().numpy()
            print(f"  {s:.1f} m/s {label:6s}: mean {t.mean():+6.1f}  median {np.median(t):+6.1f}  |mean| over robots {np.abs(t).mean():5.1f}  p10..p90 {np.percentile(t,10):+6.1f}..{np.percentile(t,90):+6.1f}  n={len(t)}")
    if hinge:
        h = torch.stack(hinge_abs)
        print(f"  hinge |angle| deg: rod mean {torch.rad2deg(h[:, ~stub].mean()).item():.2f}, p99 {torch.rad2deg(h[:, ~stub].flatten().quantile(.99)).item():.2f}, max {torch.rad2deg(h[:, ~stub].max()).item():.2f}")
    env.close()
