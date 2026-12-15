"""The paced joint-target filter at and around its command threshold."""

import torch

from robot_lab.tasks.manager_based.locomotion.velocity.mdp.paced_actions import PacedActionExport, paced_action


def test_threshold_selects_smoothing_and_negative_means_always():
    previous = torch.zeros(3, 2)
    requested = torch.ones(3, 2)
    command = torch.tensor([[0.0, 0.0, 0.0], [0.05, 0.0, 0.0], [0.0, 0.0, -0.06]])
    # Default 0.05: stop and exactly-at-threshold pass through, above it moves alpha of the way.
    assert torch.equal(paced_action(previous, requested, command, 0.25), torch.tensor([[1.0, 1.0], [1.0, 1.0], [0.25, 0.25]]))
    assert torch.equal(paced_action(previous, requested, command, 0.25, -1.0), torch.full((3, 2), 0.25))


def test_export_reads_the_last_action_and_command_from_the_observation():
    actor = torch.nn.Linear(45, 12, bias=False)
    torch.nn.init.constant_(actor.weight, 0.0)
    obs = torch.zeros(2, 45)
    obs[:, 33:45] = 2.0  # previous applied action
    obs[1, 6] = 0.5  # second robot is commanded to move
    out = PacedActionExport(actor, alpha=0.5, clip=10.0, threshold=0.05)(obs)
    assert torch.equal(out, torch.tensor([[0.0] * 12, [1.0] * 12]))
    always = torch.jit.script(PacedActionExport(actor, alpha=0.5, clip=10.0, threshold=-1.0))(obs)
    assert torch.equal(always, torch.full((2, 12), 1.0))
