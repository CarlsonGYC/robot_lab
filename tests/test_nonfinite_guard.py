"""Runaway-world guard: flagging rules and reward clearing."""

from types import SimpleNamespace

import torch

from robot_lab.tasks.manager_based.locomotion.velocity.mdp.nonfinite_guard import ZeroRunawayRewards, runaway_state


def _field(tensor):
    return SimpleNamespace(torch=tensor)


def _env(root_vel, joint_vel):
    n = len(root_vel)
    data = SimpleNamespace(
        root_link_pos_w=_field(torch.zeros(n, 3)),
        root_link_quat_w=_field(torch.tensor([[1.0, 0, 0, 0]]).repeat(n, 1)),
        root_com_vel_w=_field(root_vel),
        joint_pos=_field(torch.zeros_like(joint_vel)),
        joint_vel=_field(joint_vel),
    )
    return SimpleNamespace(scene={"robot": SimpleNamespace(data=data)}, num_envs=n, device="cpu", extras={})


def test_runaway_state_flags_nonfinite_and_impossible_speeds_only():
    root = torch.zeros(6, 6)
    joints = torch.zeros(6, 14)
    root[1, 0] = 25.0  # linear speed past 20 m/s
    root[2, 5] = 31.0  # angular speed past 30 rad/s
    joints[3, 0] = -101.0  # leg joint past 100 rad/s
    joints[4, 13] = 500.0  # a non-leg joint (rod hinge) is not speed-checked ...
    joints[5, 13] = float("nan")  # ... but any non-finite value is
    root[0, :3] = torch.tensor([3.0, 0, 0])  # a fast but plausible world
    root[0, 3:] = torch.tensor([0, 0, 10.0])
    joints[0, :12] = 59.0
    asset = SimpleNamespace(name="robot", joint_ids=list(range(12)))
    flagged = runaway_state(_env(root, joints), 20.0, 30.0, 100.0, asset)
    assert flagged.tolist() == [False, True, True, True, False, True]


def test_zero_runaway_rewards_clears_flagged_and_nonfinite_rows_and_counts_unexplained():
    n = 4
    env = _env(torch.zeros(n, 6), torch.zeros(n, 12))
    guard = ZeroRunawayRewards(SimpleNamespace(params={}), env)
    table = torch.tensor([[1.0, 2.0, 0.0], [1e9, -3.0, 0.0], [float("nan"), 1.0, 0.0], [0.5, 0.5, 0.0]])
    cfgs = {"a": SimpleNamespace(func=None), "b": SimpleNamespace(func=None), "zero": SimpleNamespace(func=guard)}
    env.reward_manager = SimpleNamespace(active_terms=list(cfgs), get_term_cfg=cfgs.__getitem__, _step_reward=table)
    flags = torch.tensor([False, True, False, False])
    env.termination_manager = SimpleNamespace(get_term=lambda name: flags if name == "runaway" else None)

    out = guard(env, "runaway")

    assert torch.equal(out, torch.zeros(n))
    assert table.tolist() == [[1.0, 2.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.5, 0.5, 0.0]]
    guard.reset(torch.tensor([1, 2]))
    assert env.extras["log"]["Metrics/guard/nonfinite_reward_worlds"].item() == 1.0  # world 2 only
    assert guard.unexplained.tolist() == [0.0, 0.0, 0.0, 0.0]


def test_zero_runaway_rewards_refuses_to_run_unless_last():
    env = _env(torch.zeros(2, 6), torch.zeros(2, 12))
    guard = ZeroRunawayRewards(SimpleNamespace(params={}), env)
    cfgs = {"zero": SimpleNamespace(func=guard), "late": SimpleNamespace(func=None)}
    env.reward_manager = SimpleNamespace(active_terms=list(cfgs), get_term_cfg=cfgs.__getitem__,
                                         _step_reward=torch.zeros(2, 2))
    env.termination_manager = SimpleNamespace(get_term=lambda name: torch.zeros(2, dtype=torch.bool))
    try:
        guard(env, "runaway")
    except RuntimeError:
        return
    raise AssertionError("expected RuntimeError")
