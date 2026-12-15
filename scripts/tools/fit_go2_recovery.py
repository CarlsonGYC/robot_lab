"""Fit the transition from a slow forward gait to the parent balance controller."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from calibrate_go2_cadence import PacedPolicy, score_commands
from eval_go2_mujoco import REFERENCE, build_model
from eval_go2_swing import FootReplay, swings
from record_go2_mujoco import FORWARD, MANEUVERS, PULSES, STOP, rollout, response


class RecoveryBlend(torch.nn.Module):
    def __init__(self, slow, parent, tilt, rate):
        super().__init__()
        self.slow, self.parent = slow, parent
        self.tilt, self.rate = float(tilt), float(rate)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        tilt = torch.linalg.vector_norm(obs[:, 3:5], dim=1, keepdim=True)
        rate = torch.linalg.vector_norm(obs[:, :2], dim=1, keepdim=True) / 0.25
        balance = torch.maximum((tilt - self.tilt) / 0.08, (rate - self.rate) / 0.7).clamp(0.0, 1.0)
        moving = torch.amax(obs[:, 6:9].abs(), dim=1, keepdim=True) > 0.05
        blend = torch.where(moving, balance, 1.0)
        return torch.lerp(self.slow(obs), self.parent(obs), blend).clamp(-10.0, 10.0)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("train_export", "calibration", "parent", "output"):
        ap.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    trained = torch.jit.load(str(args.train_export)).eval().actor
    parent = torch.jit.load(str(args.parent)).eval()
    cfg = next(iter(yaml.safe_load((REFERENCE / "config.yaml").read_text()).values()))
    names = json.loads((REFERENCE / "export_receipt.json").read_text())["joint_names"]
    sims = [FootReplay(build_model((1.5, 0.48, x, 0.0))[0], cfg, names) for x in (0.05, 0.10)]
    # Screen the slower candidates, using independent training rollouts including transitions and pushes.
    choices = [r for r in json.loads(args.calibration.read_text())["candidates"] if r["forward_hz"] <= 2.55]

    def controller(row, tilt, rate):
        slow = PacedPolicy(trained, row["alpha"], row["posture"], *row["gains"]).eval()
        return RecoveryBlend(slow, parent, tilt, rate).eval()

    records = []
    for row in choices:
        for tilt, rate in ((0.055, 0.55), (0.09, 0.75), (0.13, 1.0), (0.18, 1.35)):
            policy = torch.jit.script(controller(row, tilt, rate))
            tests = [
                score_commands(sim, policy, cmd, 32800 + 10 * j + k, with_instability=True)
                for j, sim in enumerate(sims)
                for k, cmd in enumerate([FORWARD, MANEUVERS])
            ]
            instability = sum(bad for _, bad in tests)
            failures = 0
            freq = []
            speeds = []
            for j, sim in enumerate(sims):
                for k, p in enumerate(PULSES):
                    r = rollout(sim, policy, [(1.0, STOP), (5.0, p.cmd), (2.0, STOP)], 33600 + 100 * j + k, p)
                    v = response(r, p)
                    instability += v["instability"]
                    failures += int(v["recovery_s"] is None or v["instability"])
                r = rollout(sim, policy, [(1.0, STOP), (8.0, (0.8, 0.0, 0.0)), (2.0, STOP)], 34400 + j)
                events = list(swings(np.asarray(sim.heights)[600:1800]))
                for leg in range(4):
                    intervals = [period for foot, _, period in events if foot == leg and period is not None]
                    freq.append(1 / np.median(intervals) if intervals else 0.0)
                speeds.append(r["trace"][150:450, 2].mean())
                instability += int(((r["trace"][:, 5] > 60) | (r["trace"][:, 6] < 0.16)).any())
            records.append(
                dict(
                    alpha=row["alpha"],
                    posture=row["posture"],
                    gains=row["gains"],
                    tilt=tilt,
                    rate=rate,
                    hz=float(np.median(freq)),
                    actual_vx=float(np.mean(speeds)),
                    unstable=instability,
                    failures=failures,
                    score=float(np.mean([s for s, _ in tests])),
                )
            )

    def rank(r):
        error = abs(r["hz"] - 2.0)
        miss = max(0.0, error - 0.30) + max(0.0, abs(r["actual_vx"] - 0.8) - 0.15)
        return (r["unstable"], round(miss, 2), r["failures"], r["score"] + error)

    chosen = min(records, key=rank)
    policy = controller(chosen, chosen["tilt"], chosen["rate"])
    scripted = torch.jit.script(policy)
    path = args.output / "policy.pt"
    scripted.save(str(path))
    samples = torch.randn(20, 45, generator=torch.Generator().manual_seed(17))
    torch.testing.assert_close(torch.jit.load(str(path))(samples), policy(samples))
    (args.output / "fit.json").write_text(
        json.dumps(
            dict(
                train_export=str(args.train_export.resolve()),
                parent=str(args.parent.resolve()),
                chosen=chosen,
                candidates=records,
            ),
            indent=2,
        )
    )
    print(chosen, flush=True)


if __name__ == "__main__":
    main()
