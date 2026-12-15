"""Joint-target interpolation for the 50 Hz paced Go2 policy."""

import torch
from isaaclab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg
from isaaclab.utils import configclass


def paced_action(
    previous: torch.Tensor, requested: torch.Tensor, command: torch.Tensor, alpha: float, threshold: float = 0.05
) -> torch.Tensor:
    """Smooth while any command exceeds the threshold; below it use the full bandwidth.

    A negative threshold smooths at every command, including stop.
    """
    moving = torch.amax(torch.abs(command), dim=-1, keepdim=True) > threshold
    return torch.where(moving, torch.lerp(previous, requested, alpha), requested)


class PacedJointPositionAction(JointPositionAction):
    def process_actions(self, actions: torch.Tensor):
        cmd = self._env.command_manager.get_command("base_velocity")
        applied = paced_action(self.raw_actions, actions, cmd, self.cfg.alpha, self.cfg.command_threshold)
        super().process_actions(applied)


@configclass
class PacedJointPositionActionCfg(JointPositionActionCfg):
    class_type: type = PacedJointPositionAction
    alpha: float = 0.18
    command_threshold: float = 0.05
    """Smoothing applies while max |command| exceeds this; negative means always."""


class PacedActionExport(torch.nn.Module):
    """Stateless public policy. RC4 inputs 33:45 hold the last applied action."""

    def __init__(self, actor, alpha: float, clip: float, threshold: float = 0.05):
        super().__init__()
        self.actor = actor
        self.alpha = alpha
        self.clip = clip
        self.threshold = threshold

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        raw = self.actor(obs).clamp(-self.clip, self.clip)
        return paced_action(obs[:, 33:45], raw, obs[:, 6:9], self.alpha, self.threshold)
