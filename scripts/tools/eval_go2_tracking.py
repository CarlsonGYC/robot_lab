"""Go2 steady-state velocity tracking and fore-aft foot placement in MuJoCo, with and without the back rod.

Each policy walks every command for 8 s after a 1 s stand, with training-level sensor noise, at 0 and 15 ms
joint-command delay (rl_sar on the Go2 adds about 6-15 ms). Over the last 5 s it reports the mean trunk velocity
and, for feet on the ground, the mean fore-aft position relative to the hips in the trunk frame. Feet tucked under
the trunk (front behind its hip, rear ahead of its hip) shorten the front-to-rear stance gap; r53 keeps about 33-38 cm.

    python scripts/tools/eval_go2_tracking.py --policy new=PATH --policy r53=PATH --output DIR --workers 6
"""

import argparse
import csv
import json
import multiprocessing as mp
from collections import deque
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
import yaml

from eval_go2_mujoco import REFERENCE, SUBSTEPS, Replay, build_model

PLANTS = {"rod": (1.5, .48, .075, 0.), "no_rod": (.05, .01, 0., 0.)}
COMMANDS = [(.3, 0., 0.), (.6, 0., 0.), (1., 0., 0.), (-.5, 0., 0.), (0., .3, 0.), (0., .5, 0.), (0., 0., .8)]
FEET = ("FL_foot", "FR_foot", "RL_foot", "RR_foot")
HIPS = ("FL_hip", "FR_hip", "RL_hip", "RR_hip")
STEPS, START, SETTLE = 450, 50, 200  # policy steps: total, command onset, start of the measured window


def run(job):
    label, path, plant, delay_ms, cmd = job
    torch.set_num_threads(1)
    actor = torch.jit.load(path, map_location="cpu").eval()
    cfg = next(iter(yaml.safe_load((REFERENCE / "config.yaml").read_text()).values()))
    joints = json.loads((REFERENCE / "export_receipt.json").read_text())["joint_names"]
    sim = Replay(build_model(PLANTS[plant])[0], cfg, joints)
    feet = [sim.m.body(n).id for n in FEET]
    hip_x = np.array([sim.m.body(n).pos[0] for n in HIPS])
    sim.reset()
    rng = np.random.default_rng([7, COMMANDS.index(tuple(cmd)), delay_ms])
    noise = rng.uniform(-1, 1, (STEPS, 45)) * sim.sigmas
    noise[:, 9:21] += rng.uniform(-.015, .015, 12)
    queue = deque(sim.home.copy() for _ in range(delay_ms // 5))
    previous, velocity, foot_x, foot_z = np.zeros(12), [], [], []
    with torch.inference_mode():
        for k in range(STEPS):
            command = np.array(cmd if k >= START else (0., 0., 0.))
            previous, target = sim.policy_target(actor, command, previous, noise[k])
            for _ in range(SUBSTEPS):
                queue.append(target)
                sim.physics_step(queue.popleft())
                if k >= SETTLE:
                    rot = sim.d.xmat[sim.base].reshape(3, 3)
                    foot_x.append(((sim.d.xpos[feet] - sim.d.xpos[sim.base]) @ rot)[:, 0] - hip_x)
                    foot_z.append(sim.d.xpos[feet, 2])
            mj.mj_forward(sim.m, sim.d)
            if k >= SETTLE:
                velocity.append(sim.measure(command)[2:5])
    velocity, foot_x, foot_z = np.array(velocity).mean(0), np.array(foot_x), np.array(foot_z)
    stance = np.where(foot_z < foot_z.min(0) + .004, foot_x, np.nan)
    axis = int(np.argmax(np.abs(cmd)))
    return dict(policy=label, plant=plant, delay_ms=delay_ms, vx_cmd=cmd[0], vy_cmd=cmd[1], yaw_cmd=cmd[2],
                vx=velocity[0], vy=velocity[1], yaw=velocity[2], tracking=velocity[axis] / cmd[axis],
                front_offset_m=float(np.nanmean(stance[:, :2])), rear_offset_m=float(np.nanmean(stance[:, 2:])),
                stance_gap_m=float(np.nanmean(stance[:, :2]) - np.nanmean(stance[:, 2:]) + hip_x[0] - hip_x[2]),
                fell=bool(sim.d.xpos[sim.base, 2] < .15))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy", action="append", required=True, help="LABEL=PATH of an exported policy.pt")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--delays-ms", type=int, nargs="+", default=[0, 15])
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    policies = [p.split("=", 1) for p in args.policy]
    jobs = [(label, str(Path(path).resolve()), plant, d, c) for label, path in policies for plant in PLANTS
            for d in args.delays_ms for c in COMMANDS]
    args.output.mkdir(parents=True, exist_ok=True)
    with mp.get_context("fork").Pool(args.workers) as pool:
        rows = pool.map(run, jobs)
    with (args.output / "tracking.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    names = [" ".join(f"{v:g}" for v in c) for c in COMMANDS]
    print(f"{'policy':26s} {'plant':6s} {'delay':>5s} | " + " ".join(f"{n:>9s}" for n in names)
          + " | front/rear stance offset at 0.6 m/s, gap")
    for label, _ in policies:
        for plant in PLANTS:
            for d in args.delays_ms:
                rs = [r for r in rows if (r["policy"], r["plant"], r["delay_ms"]) == (label, plant, d)]
                cells = [f"{r['tracking']:7.0%}{'F' if r['fell'] else ' '} " for r in rs]
                g = next(r for r in rs if (r["vx_cmd"], r["vy_cmd"], r["yaw_cmd"]) == (.6, 0., 0.))
                print(f"{label:26s} {plant:6s} {d:3d}ms | " + " ".join(cells)
                      + f" | {100*g['front_offset_m']:+5.1f} / {100*g['rear_offset_m']:+5.1f} cm, {100*g['stance_gap_m']:4.1f} cm")
