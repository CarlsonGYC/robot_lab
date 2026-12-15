"""Fit a 50 Hz action filter and command gains on native MuJoCo training rollouts."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from eval_go2_mujoco import REFERENCE, build_model
from eval_go2_swing import FootReplay, swings
from record_go2_mujoco import FORWARD, MANEUVERS, PULSES, STOP, response, rollout, speed_plan


class PacedPolicy(torch.nn.Module):
    """Uses the previous applied action already present in the RC4 observation."""

    def __init__(self, actor, alpha, posture_alpha, forward, reverse, lateral, yaw):
        super().__init__()
        self.actor = actor
        self.alpha = float(alpha)
        self.posture_alpha = float(posture_alpha)
        # RC4 joint order FR, FL, RR, RL; hips are mirrored across sides.
        self.register_buffer("diagonal", torch.tensor([1.0, -1.0, -1.0, 1.0]).view(1, 4, 1))
        self.register_buffer(
            "mirror", torch.tensor([[1.0, 1.0, 1.0], [-1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [-1.0, 1.0, 1.0]])
        )
        self.forward_gain = float(forward)
        self.reverse_gain = float(reverse)
        self.lateral_gain = float(lateral)
        self.yaw_gain = float(yaw)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        command = obs[:, 6:9]
        # Relax the filter when balance corrections are needed. Gravity XY is
        # dimensionless; the two thresholds correspond to about 10 and 20 degrees.
        tilt = torch.linalg.vector_norm(obs[:, 3:5], dim=1, keepdim=True)
        relax = ((tilt - 0.17) / 0.17).clamp(0.0, 1.0)
        relax = torch.where(torch.amax(torch.abs(command), dim=1, keepdim=True) > 0.05, relax, 1.0)
        alpha = self.alpha + (1.0 - self.alpha) * relax
        x = obs.clone()
        gx = torch.where(command[:, 0] >= 0.0, self.forward_gain, self.reverse_gain)
        gain = torch.stack((gx, torch.full_like(gx, self.lateral_gain), torch.full_like(gx, self.yaw_gain)), 1)
        x[:, 6:9] = command * (1.0 + (gain - 1.0) * (1.0 - relax))
        previous = obs[:, 33:45]
        change = (self.actor(x).clamp(-10.0, 10.0) - previous).reshape(-1, 4, 3) * self.mirror
        trot = self.diagonal * (self.diagonal * change).mean(dim=1, keepdim=True)
        posture = self.posture_alpha + (1.0 - self.posture_alpha) * relax
        applied = alpha.unsqueeze(-1) * trot + posture.unsqueeze(-1) * (change - trot)
        return (previous + (applied * self.mirror).reshape(-1, 12)).clamp(-10.0, 10.0)


def score_commands(sim, actor, cmds, seed, with_instability=False):
    hold = 5
    run = rollout(sim, actor, speed_plan(cmds, hold), seed)
    h = np.asarray(sim.heights)
    scores = []
    for i, cmd in enumerate(cmds):
        start, end = 3 + i * hold, 1 + (i + 1) * hold
        a = run["trace"][start * 50 : end * 50]
        heights = h[start * 200 : end * 200]
        raw = np.sum(np.diff((heights > 0.001).astype(int), axis=0) == 1, axis=0) / (end - start)
        peaks = [mm for _, mm, _ in swings(heights)]
        # Penalize both missing feet and small rapid taps via unfiltered counts.
        rhythm = np.mean((raw - 2.0) ** 2)
        velocity = np.sum(((np.asarray(cmd) - a[:, 2:5].mean(0)) / [0.2, 0.15, 0.2]) ** 2)
        clearance = np.mean(np.asarray(peaks) < 30) if peaks else 1.0
        tilt = np.maximum(a[:, 5] - 10.0, 0).mean()
        tip_error = np.mean(np.sum(a[:, :2] ** 2, axis=1))
        scores.append(rhythm + 0.65 * velocity + 1.1 * clearance + 0.1 * tilt + 0.6 * tip_error)
    bad = np.any((run["trace"][:, 5] > 60) | (run["trace"][:, 6] < 0.16))
    score = float(np.mean(scores) + 100 * bad)
    return (score, int(bad)) if with_instability else score


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--policy", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    trained = torch.jit.load(str(args.policy), map_location="cpu").eval()
    base = trained.actor
    if not hasattr(trained, "alpha"):
        raise ValueError("Expected the exported paced-action policy")
    cfg = next(iter(yaml.safe_load((REFERENCE / "config.yaml").read_text()).values()))
    names = json.loads((REFERENCE / "export_receipt.json").read_text())["joint_names"]
    # Calibration uses fresh seeds; the comparison benchmarks use other draws.
    sims = [FootReplay(build_model((1.5, 0.48, x, 0.0))[0], cfg, names) for x in (0.05, 0.10)]
    groups = [FORWARD[:5], FORWARD[5:], MANEUVERS[:4], MANEUVERS[4:6]]
    rows = []
    finalists = []
    blends = [(a, b) for a in (0.09, 0.12, 0.15, 0.18) for b in (a, 0.35, 0.65)]
    blends.extend([(0.105, 0.105), (0.135, 0.135)])
    for alpha, posture in blends:
        gains = [1.0, 1.0, 1.0, 1.0]
        for axis, (commands, options) in enumerate(
            zip(
                groups,
                ([1.0, 1.5, 1.75, 2.0, 2.25, 2.5], [1.0, 1.5, 2.0, 2.5], [1.0, 1.5, 2.0, 2.5], [1.0, 1.4, 1.8, 2.2]),
                strict=True,
            )
        ):
            trials = []
            for gain in options:
                gains[axis] = gain
                actor = torch.jit.script(PacedPolicy(base, alpha, posture, *gains).eval())
                score = np.mean(
                    [score_commands(sim, actor, commands, 25200 + 100 * j + axis) for j, sim in enumerate(sims)]
                )
                rows.append(dict(alpha=alpha, posture=posture, axis=axis, gain=gain, score=score))
                trials.append((score, gain))
            gains[axis] = min(trials)[1]
        actor = torch.jit.script(PacedPolicy(base, alpha, posture, *gains).eval())
        scores = [
            score_commands(sim, actor, commands, 26800 + j * 10 + k, with_instability=True)
            for j, sim in enumerate(sims)
            for k, commands in enumerate([FORWARD, MANEUVERS])
        ]
        rates = []
        forward_speeds = []
        unstable = sum(bad for _, bad in scores)
        for j, sim in enumerate(sims):
            probe = rollout(sim, actor, [(1.0, STOP), (8.0, (0.8, 0.0, 0.0)), (2.0, STOP)], 28100 + j)
            for leg in range(4):
                periods = [
                    dt for foot, _, dt in swings(np.asarray(sim.heights)[600:1800]) if foot == leg and dt is not None
                ]
                rates.append(1 / np.median(periods) if periods else 0.0)
            forward_speeds.append(probe["trace"][150:450, 2].mean())
            unstable += int(((probe["trace"][:, 5] > 60) | (probe["trace"][:, 6] < 0.16)).any())
        failures = 0
        for j, sim in enumerate(sims):
            for k, pulse in enumerate(PULSES):
                r = rollout(sim, actor, [(1.0, STOP), (5.0, pulse.cmd), (2.0, STOP)], 27200 + 100 * j + k, pulse)
                resp = response(r, pulse)
                failures += int(resp["recovery_s"] is None or resp["instability"])
                unstable += resp["instability"]
        finalists.append(
            dict(
                alpha=alpha,
                posture=posture,
                gains=list(gains),
                score=float(np.mean([s for s, _ in scores])),
                push_failures=failures,
                unstable=unstable,
                forward_hz=float(np.median(rates)),
                forward_speed=float(np.mean(forward_speeds)),
            )
        )

    def rank(row):
        target_error = abs(row["forward_hz"] - 2.0)
        miss = max(0.0, target_error - 0.30) + max(0.0, abs(row["forward_speed"] - 0.8) - 0.15)
        return (row["unstable"], round(miss, 2), row["score"] + 0.25 * row["push_failures"] + target_error)

    chosen = min(finalists, key=rank)
    actor = PacedPolicy(base, chosen["alpha"], chosen["posture"], *chosen["gains"]).eval()
    scripted = torch.jit.script(actor)
    x = torch.randn(16, 45, generator=torch.Generator().manual_seed(44))
    torch.testing.assert_close(scripted(x), actor(x))
    scripted.save(str(args.output / "policy.pt"))
    torch.testing.assert_close(torch.jit.load(str(args.output / "policy.pt"))(x), actor(x))
    (args.output / "fit.json").write_text(
        json.dumps(dict(base=str(args.policy.resolve()), chosen=chosen, candidates=finalists), indent=2)
    )
    with (args.output / "fit.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print(chosen, flush=True)


if __name__ == "__main__":
    main()
