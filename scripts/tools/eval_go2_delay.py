"""Go2 robustness in MuJoCo to actuation delay, with and without the back rod.

Each policy runs the eval_go2_mujoco trial (stand 1 s, command profile 7 s with a push at 5 s, stand 2 s) with
training-level sensor noise, for every command profile, push direction and strength, on the nominal rod and on a
bare Go2 (10 g stub), at each delay. The joint target reaches the PD controller `delay` ms after the policy step,
as rl_sar's send loop and the motors add on the robot. All policies see the same seeds.

    python scripts/tools/eval_go2_delay.py --policy new=PATH --policy r53=PATH --output DIR --workers 6
"""

import argparse
import csv
import json
import multiprocessing as mp
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
import yaml

from eval_go2_mujoco import NAMES, PROFILES, REFERENCE, SUBSTEPS, Replay, build_model, measure_trial
from robot_lab.assets.go2_rod import rod_dimensions

PLANTS = {"rod": rod_dimensions(1913)[0], "no_rod": (0.05, 0.01, 0.0, 0.0)}
PHYSICS_MS = 5


def trial(sim, actor, profile, sign, strong, seed, delay_steps):
    sim.reset()
    rng = np.random.default_rng(seed)
    noise = rng.uniform(-1., 1., (500, 45)) * sim.sigmas
    noise[:, 9:21] += rng.uniform(-.015, .015, 12)  # fixed encoder offset
    previous, trace = np.zeros(12), np.empty((500, 7))
    pending = [(0, sim.home.copy())]  # (first physics step at the motors, target)
    rate, steps, last = [], [], None
    for k in range(500):
        cmd = PROFILES[profile] if 50 <= k < 400 else PROFILES[0]
        if k == 250:
            sim.push(sign, strong)
        previous, target = sim.policy_target(actor, cmd, previous, noise[k])
        pending.append((SUBSTEPS * k + delay_steps, target))
        for j in range(SUBSTEPS):
            while len(pending) > 1 and pending[1][0] <= SUBSTEPS * k + j:
                pending.pop(0)
            sim.physics_step(pending[0][1])
        mj.mj_forward(sim.m, sim.d)
        trace[k] = sim.measure(cmd)
        if 100 <= k < 250 or k >= 450:  # standing still, before the push and after the stop
            rate.append(np.linalg.norm(sim.d.qvel[3:6]))
            if last is not None:
                steps.append(np.abs(target - last).max())
        last = target
    if not np.isfinite(trace).all():
        raise RuntimeError("Invalid MuJoCo trajectory")
    return trace, float(np.sqrt(np.mean(np.square(rate)))), float(np.sqrt(np.mean(np.square(steps))))


def run(job):
    label, path, plant, delay_ms, profile, sign, strong, rep = job
    torch.set_num_threads(1)
    actor = torch.jit.load(path, map_location="cpu").eval()
    cfg = next(iter(yaml.safe_load((REFERENCE / "config.yaml").read_text()).values()))
    joints = json.loads((REFERENCE / "export_receipt.json").read_text())["joint_names"]
    sim = Replay(build_model(PLANTS[plant])[0], cfg, joints)
    seed = np.random.SeedSequence([4401, list(PLANTS).index(plant), delay_ms, profile, sign + 1, strong, rep])
    with torch.inference_mode():
        a, rate, step = trial(sim, actor, profile, sign, strong, seed, delay_ms // PHYSICS_MS)
    return dict(policy=label, plant=plant, delay_ms=delay_ms, profile=NAMES[profile], push_sign=sign, strong=strong,
                repeat=rep, stand_rate=rate, stand_target_step=step, **measure_trial(a, profile))


def summarize(rows):
    out = []
    keys = sorted({(r["policy"], r["plant"], r["delay_ms"]) for r in rows},
                  key=lambda k: ([r["policy"] for r in rows].index(k[0]), k[1] != "rod", k[2]))
    for policy, plant, delay in keys:
        r = [x for x in rows if (x["policy"], x["plant"], x["delay_ms"]) == (policy, plant, delay)]
        moving = [x for x in r if x["profile"] != "stand"]
        out.append(dict(policy=policy, plant=plant, delay_ms=delay, trials=len(r), fell=sum(x["fell"] for x in r),
                        recovered=sum(x["recovered"] for x in r),
                        stand_rate=np.mean([x["stand_rate"] for x in r]),
                        stand_target_step=np.mean([x["stand_target_step"] for x in r]),
                        forward_vx=np.mean([x["actual_vx"] for x in r if x["profile"] == "forward"]),
                        moving_tip_mse=np.mean([x["steady_tip_mse"] for x in moving]),
                        stop_mse=np.mean([x["stop_mse"] for x in r]), peak_tilt=np.mean([x["peak_tilt"] for x in r])))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy", action="append", required=True, help="LABEL=PATH of an exported policy.pt")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--delays-ms", type=int, nargs="+", default=[0, 10, 20, 30])
    parser.add_argument("--plants", nargs="+", choices=list(PLANTS), default=list(PLANTS))
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if any(d % PHYSICS_MS for d in args.delays_ms):
        parser.error(f"delays must be multiples of the {PHYSICS_MS} ms physics step")
    policies = [p.split("=", 1) for p in args.policy]
    jobs = [(label, str(Path(path).resolve()), plant, d, profile, sign, strong, rep)
            for label, path in policies for plant in args.plants for d in args.delays_ms for profile in range(len(NAMES))
            for sign in (-1, 1) for strong in (0, 1) for rep in range(args.repeats)]
    args.output.mkdir(parents=True, exist_ok=True)
    with mp.get_context("fork").Pool(args.workers) as pool:
        rows = pool.map(run, jobs)
    with (args.output / "trials.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = summarize(rows)
    with (args.output / "summary.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    (args.output / "run.json").write_text(json.dumps(dict(policies=dict(policies), delays_ms=args.delays_ms,
                                                          plants={p: PLANTS[p] for p in args.plants},
                                                          repeats=args.repeats, mujoco=mj.__version__), indent=2))
    print(f"{'policy':24s} {'plant':6s} {'delay':>5s} {'fell':>6s} {'pushes ok':>9s} {'stand rate':>10s} "
          f"{'stand step':>10s} {'fwd vx':>6s} {'tip mse':>7s} {'stop mse':>8s} {'tilt':>5s}")
    for s in summary:
        print(f"{s['policy']:24s} {s['plant']:6s} {s['delay_ms']:3d}ms {s['fell']:3d}/{s['trials']:<2d} "
              f"{s['recovered']:4d}/{s['trials']:<3d} {s['stand_rate']:6.2f} r/s {s['stand_target_step']:7.3f} rd "
              f"{s['forward_vx']:6.2f} {s['moving_tip_mse']:7.3f} {s['stop_mse']:8.3f} {s['peak_tilt']:4.1f}")
