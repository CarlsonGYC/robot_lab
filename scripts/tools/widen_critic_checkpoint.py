"""Append critic inputs to an rsl_rl checkpoint so a task with extra privileged terms can resume from it.

New inputs must be appended after the existing critic terms. Their first-layer weights start at zero, so the
critic's values are unchanged; the observation normalizer gets mean 0 and the given std per new input (its
sample count is already large, so these stay close to the given values); Adam moments for the new columns are
zero. The actor is untouched.

RodWobble appends heading_error (rad), rod_joint_pos (roll, pitch; rad) and rod_joint_vel (roll, pitch; rad/s):
    widen_critic_checkpoint.py SRC.pt DST.pt --std 0.2 0.03 0.03 0.5 0.5
"""

import argparse
from pathlib import Path

import torch

WOBBLE_STDS = (0.2, 0.03, 0.03, 0.5, 0.5)


def widen(checkpoint: dict, stds) -> tuple[int, int]:
    critic = checkpoint["critic_state_dict"]
    weight = critic["mlp.0.weight"]
    old_shape = tuple(weight.shape)
    count = len(stds)
    std = torch.tensor(stds, dtype=weight.dtype).unsqueeze(0)
    critic["mlp.0.weight"] = torch.cat((weight, weight.new_zeros(weight.shape[0], count)), dim=1)
    if "obs_normalizer._mean" in critic:
        critic["obs_normalizer._mean"] = torch.cat((critic["obs_normalizer._mean"], torch.zeros_like(std)), dim=1)
        critic["obs_normalizer._var"] = torch.cat((critic["obs_normalizer._var"], std.square()), dim=1)
        critic["obs_normalizer._std"] = torch.cat((critic["obs_normalizer._std"], std), dim=1)
    optimizer = checkpoint.get("optimizer_state_dict") or {}
    matched = 0
    for state in optimizer.get("state", {}).values():
        if tuple(state.get("exp_avg", torch.empty(0)).shape) == old_shape:
            for key in ("exp_avg", "exp_avg_sq"):
                state[key] = torch.cat((state[key], state[key].new_zeros(old_shape[0], count)), dim=1)
            matched += 1
    if optimizer and matched != 1:
        raise ValueError(f"Expected one optimizer state shaped {old_shape}, found {matched}")
    return old_shape[1], old_shape[1] + count


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--std", type=float, nargs="+", default=list(WOBBLE_STDS),
                        help="Normalizer std per appended input, in critic order (default: RodWobble's five).")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    checkpoint = torch.load(args.source, map_location="cpu", weights_only=False)
    before, after = widen(checkpoint, args.std)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, args.output)
    print(f"critic inputs {before} -> {after}; iteration {checkpoint['iter']}; wrote {args.output}")


if __name__ == "__main__":
    main()
