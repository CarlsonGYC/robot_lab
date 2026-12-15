"""Resample the gyro for settled, upright Go2 standing states in the PPO auxiliary loss."""

import torch


def resample_standing_gyro(env, obs=None, actions=None):
    if actions is not None:
        return None, torch.cat((actions, actions), dim=0)

    policy = obs["policy"]
    critic = obs["critic"]
    # Clean critic layout: body linear velocity, angular velocity, projected gravity, command.
    quiet = (
        (policy[:, 6:9] == 0).all(dim=-1)
        & (obs["command_timing"][:, 0] >= 0.55)
        & (critic[:, :3].norm(dim=-1) < 0.12)
        & (critic[:, 3:6].norm(dim=-1) < 0.45)
        & (critic[:, 8] < -0.985)
    )
    # The original rollout already contains one independent sample. Draw the second using
    # the same clean body angular velocity and sensor model, keeping previous actions paired.
    gyro = (critic[:, 3:6] + torch.empty_like(policy[:, :3]).uniform_(-0.2, 0.2)) * 0.25
    other = obs.clone()
    other["policy"][:, :3] = torch.where(quiet[:, None], gyro, policy[:, :3])
    return torch.cat((obs, other), dim=0), None
