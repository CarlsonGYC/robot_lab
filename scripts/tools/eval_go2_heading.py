"""Heading drift under straight forward commands in native MuJoCo, with and without the rod.

Each trial stands 1 s, walks forward for 11 s and measures the last 10 s: mean lateral velocity, heading
change and path angle relative to the heading at the start of the window (+ = left). A policy can keep vy
near zero and still walk a curve by turning slowly; the heading change shows that, the path angle shows
what the operator sees. --wobble hinges the rod with a spring and damper as in RodWobble.

Reference (2026-12-11, 15 ms delay, 4 seeds, mean heading change over 10 s at 0.3 / 0.6 / 1.0 m/s, rod):
51040 +15 / +8 / +33 deg, 51044 -41 / -30 / -41, 51016 +8 / +27 / +28, r53 +6 / +5 / +9.

    eval_go2_heading.py s60=results/go2_rod_reach/51040_reach_track/policy.pt --output heading.csv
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

PLANTS = {"rod": (1.5, 0.48, 0.075, 0.0), "no_rod": (0.05, 0.01, 0.0, 0.0)}
SETTLE, WINDOW = 100, 500  # policy steps (50 Hz)


def yaw(q):
    w, x, y, z = q
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def trial(job):
    label, path, plant, speed, seed, delay_ms, wobble = job
    torch.set_num_threads(1)
    actor = torch.jit.load(path, map_location="cpu").eval()
    cfg = next(iter(yaml.safe_load((REFERENCE / "config.yaml").read_text()).values()))
    joints = json.loads((REFERENCE / "export_receipt.json").read_text())["joint_names"]
    sim = Replay(build_model(PLANTS[plant], wobble=wobble if plant == "rod" else None)[0], cfg, joints)
    sim.reset()
    rng = np.random.default_rng([11, seed, int(speed * 10), delay_ms])
    steps = SETTLE + WINDOW
    noise = rng.uniform(-1, 1, (steps, 45)) * sim.sigmas
    noise[:, 9:21] += rng.uniform(-0.015, 0.015, 12)  # encoder bias, as in training
    queue = deque(sim.home.copy() for _ in range(delay_ms // 5))
    previous = np.zeros(12)
    vy, start, fell = [], None, False
    with torch.inference_mode():
        for k in range(steps):
            cmd = np.array((speed, 0.0, 0.0) if k >= 50 else (0.0, 0.0, 0.0))
            previous, target = sim.policy_target(actor, cmd, previous, noise[k])
            for _ in range(SUBSTEPS):
                queue.append(target)
                sim.physics_step(queue.popleft())
            mj.mj_forward(sim.m, sim.d)
            up = sim.d.xmat[sim.base].reshape(3, 3)[2, 2]
            fell |= sim.d.xpos[sim.base, 2] < 0.16 or up < 0.5  # trunk below 16 cm or tilted past 60 deg
            if k == SETTLE:
                start = (sim.d.qpos[:2].copy(), yaw(sim.d.qpos[3:7]))
            if k >= SETTLE:
                vy.append(sim.measure(cmd)[3])
    p0, y0 = start
    d = sim.d.qpos[:2] - p0
    forward, lateral = np.cos(y0) * d[0] + np.sin(y0) * d[1], -np.sin(y0) * d[0] + np.cos(y0) * d[1]
    turn = np.degrees(np.angle(np.exp(1j * (yaw(sim.d.qpos[3:7]) - y0))))
    return dict(policy=label, plant=plant, speed=speed, seed=seed, delay_ms=delay_ms, fell=bool(fell),
                vy=float(np.mean(vy)),
                heading_deg=float(turn), path_deg=float(np.degrees(np.arctan2(lateral, forward))),
                forward_m=float(forward), lateral_m=float(lateral))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("policies", nargs="+", help="LABEL=POLICY.pt (TorchScript with the action filter)")
    parser.add_argument("--speeds", type=float, nargs="+", default=[0.3, 0.6, 1.0])
    parser.add_argument("--seeds", type=int, default=4)
    parser.add_argument("--delay-ms", type=int, default=15)
    parser.add_argument("--wobble", type=float, nargs=2, metavar=("STIFFNESS", "DAMPING"),
                        help="Hinge the rod (N*m/rad, N*m*s/rad), e.g. 150 1.5")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    policies = [entry.split("=", 1) for entry in args.policies]
    wobble = tuple(args.wobble) if args.wobble else None
    jobs = [(label, path, plant, speed, seed, args.delay_ms, wobble)
            for label, path in policies for plant in PLANTS for speed in args.speeds for seed in range(args.seeds)]
    with mp.get_context("fork").Pool(args.workers) as pool:
        rows = pool.map(trial, jobs)
    if args.output:
        with args.output.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(f"10 s forward after 2 s, {args.delay_ms} ms delay, {args.seeds} seeds"
          f"{f', rod hinge {wobble}' if wobble else ''}; mean (min..max), + = left")
    print(f"{'policy':14s} {'plant':6s} {'cmd':>4s} {'falls':>5s} | {'vy m/s':>20s} | {'heading change deg':>24s} | {'path angle deg':>24s}")
    for label, _ in policies:
        for plant in PLANTS:
            for speed in args.speeds:
                group = [r for r in rows if (r["policy"], r["plant"], r["speed"]) == (label, plant, speed)]

                def cell(key):
                    values = [r[key] for r in group]
                    return f"{np.mean(values):+7.2f} ({min(values):+.2f}..{max(values):+.2f})"

                falls = sum(r["fell"] for r in group)
                print(f"{label:14s} {plant:6s} {speed:4.1f} {falls:5d} | {cell('vy'):>20s} | {cell('heading_deg'):>24s} | "
                      f"{cell('path_deg'):>24s}")


if __name__ == "__main__":
    main()
