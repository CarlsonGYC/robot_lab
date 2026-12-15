"""Analytic cases for a rigid rod under translation, yaw, pitch, and falling."""

import math
from types import SimpleNamespace

import torch

from robot_lab.tasks.manager_based.locomotion.velocity.mdp.rod_rewards import (
    StrideVelocityTracking,
    predictive_rod_tilt_cost,
    rod_tip_tilt_cost,
    track_rod_tip_velocity,
)


def _rod_cases():
    # Straight, quarter-turn heading, yaw at an offset mount, pitching rods of two lengths,
    # 5 and 30 degree static tilts, and inverted at rest.
    lengths = torch.tensor([1.5, 1.5, 1.5, 1.4, 1.6, 1.5, 1.5, 1.5])
    pitch = torch.deg2rad(torch.tensor([0, 0, 0, 0, 0, 5, 30, 180.0]))
    yaw = torch.tensor([0, math.pi / 2, 0, 0, 0, 0, 0, 0])
    zeros = torch.zeros_like(lengths)
    q = torch.stack((zeros, (pitch / 2).sin(), (yaw / 2).sin(), (pitch / 2).cos() * (yaw / 2).cos()), -1)
    com_b = torch.stack((torch.full_like(lengths, 0.03), zeros, lengths / 2), -1)
    # Only the yaw-rate case needs its COM offset to compute a nonzero commanded tangential velocity.
    com_w = com_b.clone()
    com_w[:, 2] += 0.057
    lin = torch.zeros_like(com_b)
    lin[0, 0] = lin[1, 1] = 1.0
    lin[2, 1] = 2.0 * 0.03
    ang = torch.zeros_like(com_b)
    ang[2, 2] = 2.0
    ang[3:5, 1] = 1.0
    lin[3:5, 0] = lengths[3:5] / 2
    cmd = torch.zeros_like(com_b)
    cmd[:2, 0] = 1.0
    cmd[2, 2] = 2.0

    def field(tensor):
        return SimpleNamespace(torch=tensor)

    data = SimpleNamespace(
        body_com_pos_b=field(com_b[:, None]),
        body_com_pos_w=field(com_w[:, None]),
        body_link_quat_w=field(q[:, None]),
        body_com_ang_vel_w=field(ang[:, None]),
        body_com_lin_vel_w=field(lin[:, None]),
        root_link_pos_w=field(torch.zeros_like(com_b)),
        root_link_quat_w=field(q),
        projected_gravity_b=field(torch.stack((pitch.sin(), zeros, -pitch.cos()), -1)),
    )
    env = SimpleNamespace(
        scene={"robot": SimpleNamespace(data=data)},
        command_manager=SimpleNamespace(get_command=lambda _: cmd),
        num_envs=len(cmd),
        step_dt=0.02,
        device="cpu",
        extras={},
    )
    rod = SimpleNamespace(name="robot", body_ids=[0])
    return env, rod, lengths


def test_rod_tip_tracking_and_recovery():
    env, rod, lengths = _rod_cases()
    tracking = track_rod_tip_velocity(env, rod, "base_velocity", 0.6)
    torch.testing.assert_close(tracking[:3], torch.ones(3))
    torch.testing.assert_close(tracking[3:5], 1 / (1 + (lengths[3:5] / 0.6).square()))
    assert tracking[-1] == 0.0
    tilt = rod_tip_tilt_cost(env, rod, 0.2, 0.35)
    assert (tilt[:6] == 0).all()
    assert 0 < tilt[6] < tilt[7] < 1


def test_predictive_cost_rewards_recovery_and_ignores_commanded_yaw():
    env, rod, _ = _rod_cases()
    i = 6  # rod tilted forward 30 degrees
    omega = env.scene["robot"].data.body_com_ang_vel_w.torch
    cmd = env.command_manager.get_command("base_velocity")

    def cost():
        return predictive_rod_tilt_cost(env, rod, "base_velocity", 0.2, 0.2, 0.35)[i].item()

    stationary = rod_tip_tilt_cost(env, rod, 0.2, 0.35)[i]
    cmd[i, 2] = omega[i, 0, 2] = 1.5
    torch.testing.assert_close(torch.tensor(cost()), stationary)
    omega[i, 0, 1] = 1
    outward = cost()
    omega[i, 0, 1] = -1
    assert 0 < cost() < stationary < outward < 1


def test_stride_error_distinguishes_persistent_bias_and_resets_only_selected_worlds():
    env, rod, _ = _rod_cases()
    term = StrideVelocityTracking(SimpleNamespace(params={}), env)
    cmd = env.command_manager.get_command("base_velocity")
    vel = env.scene["robot"].data.body_com_lin_vel_w.torch
    cmd[:2] = 0
    vel[:2] = 0
    vel[:2, 0, 0] = 1

    def score():
        return term(env, rod, "base_velocity", 0.6, 0.25, 0.35)

    for i in range(80):
        vel[1, 0, 0] = (-1) ** i
        scores = score()
    assert scores[1] > scores[0]
    retained = term.mean_error[1].clone()
    term.reset([0])
    vel[0] = 0
    assert score()[0] == 1.0
    assert term.mean_error[1, 0] != -1 and term.mean_error[1, 0] < retained[0]


def test_turn_bias_tracks_both_signs_and_forgets_old_commands():
    from robot_lab.tasks.manager_based.locomotion.velocity.mdp.rod_rewards import TurnRateBias

    env, _, _ = _rod_cases()
    target = env.command_manager.get_command("base_velocity")
    target[:, 2] = 0
    target[:2, 2] = torch.tensor([-0.8, 0.8])
    omega = torch.zeros_like(target)
    env.scene["robot"].data.root_link_ang_vel_w = SimpleNamespace(torch=omega)
    term = TurnRateBias(SimpleNamespace(params={}), env)

    def cost():
        return term(env, "base_velocity", 0.35, 0.2)

    initial = cost()
    assert initial[0] == initial[1] and initial[0] > 0.9
    assert (initial[2:] == 0).all()
    target[0, 2] = omega[0, 2] = 0.6
    omega[1, 2] = 0.8
    after = cost()
    assert after[0] == 0 and 0 < after[1] < initial[1]
    term.reset([1])
    assert cost()[1] == 0


def test_gyro_pairs_preserve_all_inputs_outside_settled_standing():
    from tensordict import TensorDict
    from robot_lab.tasks.manager_based.locomotion.velocity.config.quadruped.unitree_go2.agents.gyro_consistency import (
        resample_standing_gyro,
    )

    n = 6
    policy = torch.zeros(n, 45)
    policy[:, 33:] = torch.arange(12)
    policy[1, 6] = 0.8
    critic = torch.zeros(n, 48)
    critic[:, 8] = -1
    critic[2, 0] = 0.6
    critic[3, 8] = -0.9
    critic[4, 3] = 1.0
    times = torch.ones(n, 1)
    times[5] = 0.2
    obs = TensorDict(dict(policy=policy.clone(), critic=critic, command_timing=times), [n])
    pair, _ = resample_standing_gyro(None, obs=obs)
    torch.testing.assert_close(obs["policy"], policy)
    torch.testing.assert_close(pair["policy"][:n], policy)
    torch.testing.assert_close(pair["policy"][n + 1:], policy[1:])
    torch.testing.assert_close(pair["policy"][n, 3:], policy[0, 3:])
    assert 0 < pair["policy"][n, :3].abs().max() <= 0.05
    actions = torch.randn(n, 12)
    _, repeated = resample_standing_gyro(None, actions=actions)
    torch.testing.assert_close(repeated[:n], repeated[n:])


def test_flat_swing_height_pays_only_once_after_a_complete_swing():
    from robot_lab.tasks.manager_based.locomotion.velocity.mdp.rod_rewards import SwingPeakClearance

    xyz = torch.zeros(2, 4, 3)
    q = torch.zeros(2, 4, 4)
    q[...,3] = 1
    gravity = torch.tensor([[0.,0.,-1.],[0.,0.,-1.]])
    command = torch.tensor([[.8,0.,0.],[0.,0.,0.]])
    data = SimpleNamespace(body_link_pos_w=SimpleNamespace(torch=xyz), body_link_quat_w=SimpleNamespace(torch=q),
                           projected_gravity_b=SimpleNamespace(torch=gravity))
    class Scene(dict):
        env_origins = torch.zeros(2,3)
    env = SimpleNamespace(scene=Scene(robot=SimpleNamespace(data=data)), num_envs=2, device='cpu', step_dt=.02,
                          command_manager=SimpleNamespace(get_command=lambda _:command))
    term = SwingPeakClearance(SimpleNamespace(params={}), env)
    foot = SimpleNamespace(name='robot', body_ids=slice(None))

    def sample(height):
        xyz[:,:,2] = .022 + height
        return term(env, foot, 'base_velocity', .036)

    # An initial airborne reset is not a completed swing.
    for h in (.036,.036,0.,.016,.036):
        assert not sample(h).any()
    torch.testing.assert_close(sample(0.), torch.tensor([2.,0.]))
    assert not sample(0.).any()
    sample(.036)
    term.reset([0])
    assert not sample(0.).any()


def test_paced_swing_timing_rewards_full_cycles_and_clears_inactive_legs():
    from robot_lab.tasks.manager_based.locomotion.velocity.mdp.rod_rewards import PacedSwingClearance

    env = SimpleNamespace(num_envs=2, device="cpu", step_dt=.02, extras={})
    term = PacedSwingClearance(SimpleNamespace(params={"target_hz": 2.0}), env)
    active = torch.ones(2, 1, dtype=torch.bool)
    on = torch.ones(2, 4, dtype=torch.bool)
    off = torch.zeros_like(on)
    # Isolate the timing reward from the independently tested clearance term.
    score = torch.ones_like(term.elapsed)

    def tick(landed):
        return term._touchdown_reward(env, landed, score, active)

    assert not tick(on).any()  # First valid landing only arms the clock.
    for _ in range(9):
        assert not tick(off).any()
    fast_rate = tick(on) * env.step_dt / .2
    assert ((fast_rate > 0) & (fast_rate < .5)).all()  # Normalize by cycle duration.
    for _ in range(24):
        tick(off)
    torch.testing.assert_close(tick(on) * env.step_dt, torch.full_like(score, .5))
    term.reset([0])
    assert not term.has_touchdown[0].any() and term.has_touchdown[1].all()
    active[1] = False
    tick(off)
    active[1] = True
    assert not tick(on).any()
    for _ in range(60):
        tick(off)
    assert not tick(on).any()  # Very long holds cannot earn a cadence bonus.


def test_paced_clearance_ramp_follows_environment_steps_through_partial_reset():
    from robot_lab.tasks.manager_based.locomotion.velocity.mdp.rod_rewards import PacedSwingClearance

    env, _, _ = _rod_cases()
    xyz = torch.zeros(env.num_envs, 4, 3)
    xyz[:, :, 2] = .022
    quat = torch.zeros(env.num_envs, 4, 4)
    quat[..., 3] = 1
    class Scene(dict):
        env_origins = torch.zeros(env.num_envs, 3)
    data = env.scene["robot"].data
    data.body_link_pos_w = SimpleNamespace(torch=xyz)
    data.body_link_quat_w = SimpleNamespace(torch=quat)
    env.scene = Scene(env.scene)
    foot = SimpleNamespace(name="robot", body_ids=slice(None))
    term = PacedSwingClearance(SimpleNamespace(params={"target_hz": 2.}), env)
    for step, hz in [(0, 4.), (3000, 3.), (6000, 2.), (10000, 2.)]:
        env.common_step_counter = step
        term.reset([0])
        score = term(env, foot, "base_velocity", .043, 2., 4., 6000)
        assert not score.any()
        assert math.isclose(term.period_s, 1/hz)


def test_filtered_action_export_matches_training_for_movement_stop_and_clipping():
    from robot_lab.tasks.manager_based.locomotion.velocity.mdp.paced_actions import (
        PacedActionExport, PacedJointPositionAction, paced_action,
    )

    class ConstantTarget(torch.nn.Module):
        def forward(self, x: torch.Tensor):
            return x[:, 9:21] * 20.

    obs = torch.zeros(3,45)
    obs[:,9:21] = 1
    obs[:,33:] = -2
    obs[0,6] = .8
    obs[1,8] = -.8
    actor = ConstantTarget()
    exported = torch.jit.script(PacedActionExport(actor,.18,10.))
    expected = paced_action(obs[:,33:], actor(obs).clamp(-10,10), obs[:,6:9], .18)
    torch.testing.assert_close(exported(obs),expected)
    torch.testing.assert_close(expected[:2],torch.full((2,12),.16))
    assert (expected[2] == 10).all()
    training = object.__new__(PacedJointPositionAction)
    training._env = SimpleNamespace(command_manager=SimpleNamespace(get_command=lambda _: obs[:,6:9]))
    training.cfg = SimpleNamespace(alpha=.18, command_threshold=.05, clip=None)
    training._raw_actions = obs[:,33:].clone()
    training._scale, training._offset = .25, 0.
    training.process_actions(actor(obs).clamp(-10,10))
    torch.testing.assert_close(training.raw_actions, exported(obs))
    torch.testing.assert_close(training.processed_actions, .25*exported(obs))


def test_trunk_height_floor_is_one_sided_bounded_and_logs_moving_height():
    from robot_lab.tasks.manager_based.locomotion.velocity.mdp.rod_rewards import TrunkHeightFloor

    height = torch.tensor([.30, .26, .25, .22, .18, .05])
    root = torch.zeros(len(height), 3)
    command = torch.zeros(len(height), 3)
    command[:5, 0] = .8  # The last world stands.

    class Scene(dict):
        env_origins = torch.zeros(len(height), 3)

    env = SimpleNamespace(
        scene=Scene(robot=SimpleNamespace(data=SimpleNamespace(root_link_pos_w=SimpleNamespace(torch=root)))),
        command_manager=SimpleNamespace(get_command=lambda _: command),
        num_envs=len(height), device="cpu", step_dt=.02, extras={},
    )
    term = TrunkHeightFloor(SimpleNamespace(params={}), env)
    robot = SimpleNamespace(name="robot")
    for _ in range(60):
        root[:, 2] = height
        cost = term(env, "base_velocity", .26, .05, robot)
    assert cost[0] == 0 and cost[1] == 0
    torch.testing.assert_close(cost[2:5], torch.tensor([.0385, .3902, .7191]), atol=1e-4, rtol=0)
    assert (cost[2:] < 1).all() and (cost.diff()[1:] > 0).all()
    # Only the walking worlds reset here; the standing one has no motion time to log.
    term.reset(torch.tensor([0, 4, 5]))
    torch.testing.assert_close(env.extras["log"]["Metrics/gait/moving_trunk_height_m"], torch.tensor(.24))
    assert term.moving_time[0] == 0 and term.moving_time[1] > 1
    env.extras.clear()
    term.reset(torch.tensor([5]))
    assert "log" not in env.extras


def test_paced_metrics_count_complete_cycles_and_landing_apex():
    from robot_lab.tasks.manager_based.locomotion.velocity.mdp.rod_rewards import PacedSwingClearance

    env = SimpleNamespace(num_envs=1, device="cpu", step_dt=.02, extras={})
    term = PacedSwingClearance(SimpleNamespace(params={"target_hz": 3.0}), env)
    active = torch.ones(1, 1, dtype=torch.bool)
    on = torch.ones(1, 4, dtype=torch.bool)
    off = torch.zeros_like(on)
    score = torch.ones(1, 4)
    # 3 Hz: one landing every 17 control steps of 20 ms, the first only arming the clock.
    for cycle in range(9):
        term.peak.fill_(.040)
        term._touchdown_reward(env, on, score, active)
        for _ in range(16):
            term._touchdown_reward(env, off, score, active)
    term.reset()
    log = env.extras["log"]
    torch.testing.assert_close(log["Metrics/gait/swing_hz"], torch.tensor(8 / (9 * 17 * .02)))
    torch.testing.assert_close(log["Metrics/gait/swing_apex_mm"], torch.tensor(40.))
    assert term.cycles.sum() == 0 and term.active_time.sum() == 0


def test_turn_bias_with_zero_min_rate_charges_heading_drift_on_straight_commands():
    from robot_lab.tasks.manager_based.locomotion.velocity.mdp.rod_rewards import TurnRateBias

    env, _, _ = _rod_cases()
    target = env.command_manager.get_command("base_velocity")
    target[:, 2] = 0
    omega = torch.zeros_like(target)
    omega[0, 2] = -0.19  # 47885 drift under a 0.6 m/s forward command
    env.scene["robot"].data.root_link_ang_vel_w = SimpleNamespace(torch=omega)
    turns_only = TurnRateBias(SimpleNamespace(params={}), env)
    straight = TurnRateBias(SimpleNamespace(params={}), env)
    assert not turns_only(env, "base_velocity", 0.35, 0.1).any()
    cost = straight(env, "base_velocity", 0.35, 0.1, 0.0)
    torch.testing.assert_close(cost[0], torch.tensor(.19**2 / (.1**2 + .19**2)))
    assert (cost[1:] == 0).all()


def test_turn_bias_moving_only_skips_zero_commands():
    from robot_lab.tasks.manager_based.locomotion.velocity.mdp.rod_rewards import TurnRateBias

    env, _, _ = _rod_cases()
    target = env.command_manager.get_command("base_velocity")
    target[:, 2] = 0
    omega = torch.zeros_like(target)
    omega[[0, 3], 2] = -0.19  # World 0 walks forward; world 3 stands.
    env.scene["robot"].data.root_link_ang_vel_w = SimpleNamespace(torch=omega)
    everywhere = TurnRateBias(SimpleNamespace(params={}), env)(env, "base_velocity", 0.35, 0.1, 0.0)
    walking = TurnRateBias(SimpleNamespace(params={}), env)(env, "base_velocity", 0.35, 0.1, 0.0, True)
    expected = torch.tensor(.19**2 / (.1**2 + .19**2))
    torch.testing.assert_close(everywhere[[0, 3]], torch.stack((expected, expected)))
    torch.testing.assert_close(walking[0], expected)
    assert walking[3] == 0 and (walking[1:] == 0).all()


def test_knee_height_floor_sums_legs_and_logs_lowest_moving_knee():
    from robot_lab.tasks.manager_based.locomotion.velocity.mdp.rod_rewards import KneeHeightFloor

    names = ["base", "RR_calf", "FL_calf", "RL_calf", "FR_calf"]  # Not in leg order.

    def find_bodies(keys, preserve_order):
        assert preserve_order
        return [names.index(k) for k in keys], keys

    # Worlds: all knees high; 47896's right-rear knee at 1.3 cm; all four at 5 cm; standing on a low knee.
    knee = torch.full((4, 4), .12)  # FL FR RL RR
    knee[1, 3] = knee[3, 3] = .013
    knee[2] = .05
    pos = torch.zeros(4, len(names), 3)
    for leg, name in enumerate(("FL_calf", "FR_calf", "RL_calf", "RR_calf")):
        pos[:, names.index(name), 2] = knee[:, leg] + 1.0
    command = torch.zeros(4, 3)
    command[:3, 0] = .2

    class Scene(dict):
        env_origins = torch.tensor([[0, 0, 1.0]]).repeat(4, 1)

    robot = SimpleNamespace(find_bodies=find_bodies, data=SimpleNamespace(body_link_pos_w=SimpleNamespace(torch=pos)))
    env = SimpleNamespace(scene=Scene(robot=robot), command_manager=SimpleNamespace(get_command=lambda _: command),
                          num_envs=4, device="cpu", step_dt=.02, extras={})
    term = KneeHeightFloor(SimpleNamespace(params={}), env)
    for _ in range(60):
        cost = term(env, "base_velocity", .08, .03)
    per_leg = .067**2 / (.03**2 + .067**2)
    torch.testing.assert_close(cost, torch.tensor([0, per_leg, 2.0, per_leg]), atol=1e-5, rtol=0)
    term.reset(torch.tensor([1, 2, 3]))
    torch.testing.assert_close(env.extras["log"]["Metrics/gait/moving_lowest_knee_m"], torch.tensor((.013 + .05) / 2))
    assert term.moving_time[1:].eq(0).all() and term.moving_time[0] > 1


def test_leg_ground_contact_counts_each_leg_once_and_ignores_feet():
    import re

    from robot_lab.tasks.manager_based.locomotion.velocity.mdp.rod_rewards import LegGroundContact

    names = ["base"] + [f"{leg}_{part}" for leg in ("FL", "FR", "RL", "RR")
                        for part in ("hip", "thigh", "calf", "calflower", "calflower1", "foot", "calf_rotor")]

    def find_sensors(key):
        return [i for i, n in enumerate(names) if re.fullmatch(key, n)], None

    history = torch.zeros(5, 3, len(names), 3)
    history[:, :, names.index("FL_foot"), 2] = 80  # Feet always carry load.
    history[1, 2, names.index("RR_calf"), 2] = 50  # Oldest history frame only.
    history[2, 0, names.index("FL_thigh"), 0] = .5  # Below threshold.
    history[2, 0, names.index("RL_calflower1"), 2] = 20
    history[2, 1, names.index("RR_calf"), 2] = 5
    history[2, 1, names.index("RR_thigh"), 2] = 5
    history[3, 0, names.index("base"), 2] = 100  # Not a leg.
    history[4, 0, names.index("FR_calflower"), 2] = 30  # Standing world.
    command = torch.zeros(5, 3)
    command[:4, 0] = .4
    sensor = SimpleNamespace(find_sensors=find_sensors,
                             data=SimpleNamespace(net_normal_forces_w_history=SimpleNamespace(torch=history)))
    env = SimpleNamespace(scene=SimpleNamespace(sensors={"contact_forces": sensor}), num_envs=5, device="cpu",
                          step_dt=.02, extras={}, command_manager=SimpleNamespace(get_command=lambda _: command))
    term = LegGroundContact(SimpleNamespace(params={"sensor_name": "contact_forces"}), env)
    assert term.bodies.shape == (4, 4)
    for _ in range(60):
        count = term(env, "contact_forces", "base_velocity")
    torch.testing.assert_close(count, torch.tensor([0., 1, 2, 0, 1]))
    term.reset(None)
    torch.testing.assert_close(env.extras["log"]["Metrics/gait/moving_leg_contact_frac"], torch.tensor(.5))


def test_stance_shank_floor_charges_loaded_feet_and_logs_rear_angle():
    import re

    from robot_lab.tasks.manager_based.locomotion.velocity.mdp.rod_rewards import StanceShankFloor

    legs = ("FL", "FR", "RL", "RR")
    names = ["base"] + [f"{leg}_{part}" for leg in legs[::-1] for part in ("thigh", "calf", "foot")]

    def find_bodies(keys, preserve_order):
        assert preserve_order
        return [names.index(k) for k in keys], keys

    def find_sensors(key):
        return [i for i, n in enumerate(names) if re.fullmatch(key, n)], None

    # Worlds: rear shanks at 20 deg and front at 40; the same unloaded (swing tuck); standing at 20 deg.
    deg = torch.tensor([[40., 40, 20, 20], [40, 40, 20, 20], [40, 40, 20, 20]])
    pos = torch.zeros(3, len(names), 3)
    for leg, name in enumerate(legs):
        rad = torch.deg2rad(deg[:, leg])
        foot = names.index(f"{name}_foot")
        pos[:, names.index(f"{name}_calf")] = torch.stack((torch.zeros(3), torch.zeros(3), .213 * rad.sin()), -1)
        # Shank points forward-down, rotated about z so only its horizontal length matters.
        pos[:, foot] = torch.stack((.213 * rad.cos() * .6, .213 * rad.cos() * .8, torch.zeros(3)), -1)
    history = torch.zeros(3, 3, len(names), 3)
    for name in legs:
        history[[0, 2], 1, names.index(f"{name}_foot"), 2] = 60  # Older frame still counts.
    history[1, 0, names.index("RL_calf"), 2] = 60  # A loaded calf is not a loaded foot.
    command = torch.zeros(3, 3)
    command[:2, 0] = .3
    robot = SimpleNamespace(find_bodies=find_bodies, data=SimpleNamespace(body_link_pos_w=SimpleNamespace(torch=pos)))
    sensor = SimpleNamespace(find_sensors=find_sensors,
                             data=SimpleNamespace(net_normal_forces_w_history=SimpleNamespace(torch=history)))

    class Scene(dict):
        sensors = {"contact_forces": sensor}

    env = SimpleNamespace(scene=Scene(robot=robot), num_envs=3, device="cpu", step_dt=.02, extras={},
                          command_manager=SimpleNamespace(get_command=lambda _: command))
    term = StanceShankFloor(SimpleNamespace(params={"sensor_name": "contact_forces"}), env)
    for _ in range(30):
        cost = term(env, "contact_forces", "base_velocity", 30.0, 10.0)
    per_rear = 100 / (100 + 100)
    torch.testing.assert_close(cost, torch.tensor([2 * per_rear, 0, 2 * per_rear]), atol=1e-4, rtol=0)
    term.reset(None)
    # Only world 0 is loaded while moving; world 2 stands.
    torch.testing.assert_close(env.extras["log"]["Metrics/gait/rear_stance_shank_deg"], torch.tensor(20.), atol=1e-3,
                               rtol=0)
    assert term.stance_time.eq(0).all()


def _reach_env(offsets, loaded, command, yaw_deg=0.0):
    """Fake robot: hips at (+-0.193, +-0.047), feet offset fore-aft in the trunk frame; trunk yawed by yaw_deg."""
    import math
    import re

    legs = ("FL", "FR", "RL", "RR")
    names = ["base"] + [f"{leg}_hip" for leg in legs] + [f"{leg}_foot" for leg in legs]
    n = offsets.shape[0]
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    rot = torch.tensor([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
    pos = torch.zeros(n, len(names), 3)
    for i, leg in enumerate(legs):
        hip = torch.tensor([.193 if i < 2 else -.193, .047 if i % 2 == 0 else -.047, .3])
        pos[:, names.index(f"{leg}_hip")] = hip @ rot.T
        foot = hip.expand(n, 3) + torch.stack((offsets[:, i], torch.zeros(n), torch.full((n,), -.28)), -1)
        pos[:, names.index(f"{leg}_foot")] = foot @ rot.T
    half = math.radians(yaw_deg) / 2
    quat = torch.tensor([0., 0., math.sin(half), math.cos(half)]).expand(n, 4)  # xyzw
    history = torch.zeros(n, 3, len(names), 3)

    def find_bodies(keys, preserve_order):
        assert preserve_order
        return [names.index(k) for k in keys], keys

    def find_sensors(key):
        return [i for i, name in enumerate(names) if re.fullmatch(key, name)], None

    data = SimpleNamespace(body_link_pos_w=SimpleNamespace(torch=pos), root_link_quat_w=SimpleNamespace(torch=quat))
    sensor = SimpleNamespace(find_sensors=find_sensors,
                             data=SimpleNamespace(net_normal_forces_w_history=SimpleNamespace(torch=history)))

    class Scene(dict):
        sensors = {"contact_forces": sensor}

    env = SimpleNamespace(scene=Scene(robot=SimpleNamespace(find_bodies=find_bodies, data=data)), num_envs=n,
                          device="cpu", step_dt=.02, extras={},
                          command_manager=SimpleNamespace(get_command=lambda _: command))

    def set_loaded(mask):
        history.zero_()
        for i, leg in enumerate(legs):
            history[:, 0, names.index(f"{leg}_foot"), 2] = 60. * mask[:, i]
    set_loaded(loaded)
    return env, set_loaded


def test_stance_foot_reach_charges_the_stance_mean_once_at_liftoff_in_the_trunk_frame():
    from robot_lab.tasks.manager_based.locomotion.velocity.mdp.rod_rewards import StanceFootReach

    # World 0: front feet 9 cm behind their hips; world 1: every foot within the 3 cm tolerance; world 2 stands.
    offsets = torch.tensor([[-.09, -.09, 0., 0.], [.02, .02, .02, .02], [-.09, -.09, 0., 0.]])
    command = torch.tensor([[.6, 0., 0.], [.6, 0., 0.], [0., 0., 0.]])
    for yaw in (0.0, 70.0):
        env, set_loaded = _reach_env(offsets, torch.ones(3, 4), command, yaw)
        term = StanceFootReach(SimpleNamespace(params={"sensor_name": "contact_forces"}), env)
        for _ in range(30):  # 0.6 s of stance: nothing is charged while the foot is down
            assert term(env, "contact_forces", "base_velocity", .03, .03).eq(0).all()
        set_loaded(torch.zeros(3, 4))
        cost = term(env, "contact_forces", "base_velocity", .03, .03)
        per_foot = .06**2 / (.03**2 + .06**2) * .25 / .02  # stance time capped at 0.25 s
        torch.testing.assert_close(cost, torch.tensor([2 * per_foot, 0., 0.]), atol=1e-4, rtol=0)
        assert term(env, "contact_forces", "base_velocity", .03, .03).eq(0).all()  # charged only once
        term.reset(None)
        log = env.extras["log"]
        torch.testing.assert_close(log["Metrics/gait/front_stance_foot_x_cm"], torch.tensor(-3.5), atol=1e-3, rtol=0)
        torch.testing.assert_close(log["Metrics/gait/rear_stance_foot_x_cm"], torch.tensor(1.0), atol=1e-3, rtol=0)
        assert term.stance_time.eq(0).all()


def test_stance_shank_floor_rear_only_ignores_front_legs():
    import re

    from robot_lab.tasks.manager_based.locomotion.velocity.mdp.rod_rewards import StanceShankFloor

    legs = ("FL", "FR", "RL", "RR")
    names = ["base"] + [f"{leg}_{part}" for leg in legs for part in ("calf", "foot")]
    pos = torch.zeros(1, len(names), 3)
    for leg in legs:  # every shank 20 deg above horizontal
        rad = torch.deg2rad(torch.tensor(20.))
        pos[0, names.index(f"{leg}_calf"), 2] = .213 * rad.sin()
        pos[0, names.index(f"{leg}_foot"), 0] = .213 * rad.cos()
    history = torch.zeros(1, 1, len(names), 3)
    for leg in legs:
        history[0, 0, names.index(f"{leg}_foot"), 2] = 60

    def find_bodies(keys, preserve_order):
        return [names.index(k) for k in keys], keys

    def find_sensors(key):
        return [i for i, name in enumerate(names) if re.fullmatch(key, name)], None

    sensor = SimpleNamespace(find_sensors=find_sensors,
                             data=SimpleNamespace(net_normal_forces_w_history=SimpleNamespace(torch=history)))

    class Scene(dict):
        sensors = {"contact_forces": sensor}

    env = SimpleNamespace(scene=Scene(robot=SimpleNamespace(find_bodies=find_bodies, data=SimpleNamespace(
        body_link_pos_w=SimpleNamespace(torch=pos)))), num_envs=1, device="cpu", step_dt=.02, extras={},
        command_manager=SimpleNamespace(get_command=lambda _: torch.tensor([[.3, 0., 0.]])))
    term = StanceShankFloor(SimpleNamespace(params={"sensor_name": "contact_forces"}), env)
    per_leg = 100 / (100 + 100)
    all_legs = term(env, "contact_forces", "base_velocity", 30.0, 10.0)
    rear = term(env, "contact_forces", "base_velocity", 30.0, 10.0, rear_only=True)
    torch.testing.assert_close(all_legs, torch.tensor([4 * per_leg]), atol=1e-4, rtol=0)
    torch.testing.assert_close(rear, torch.tensor([2 * per_leg]), atol=1e-4, rtol=0)


def test_heading_drift_charges_heading_lost_after_settling_and_restarts_on_new_commands():
    from robot_lab.tasks.manager_based.locomotion.velocity.mdp.rod_rewards import HeadingDrift, heading_error_obs

    # World 0 walks straight but turns at 0.05 rad/s; world 1 turns exactly at its commanded 0.8 rad/s;
    # world 2 turns at 0.9 under the same 0.8 command.
    cmd = torch.tensor([[0.6, 0.0, 0.0], [0.0, 0.0, 0.8], [0.0, 0.0, 0.8]])
    rate = torch.tensor([0.05, 0.8, 0.9])
    heading = torch.zeros(3)
    data = SimpleNamespace(heading_w=SimpleNamespace(torch=heading))
    env = SimpleNamespace(scene={"robot": SimpleNamespace(data=data)}, num_envs=3, step_dt=0.02, device="cpu",
                          command_manager=SimpleNamespace(get_command=lambda _: cmd))
    assert torch.equal(heading_error_obs(env), torch.zeros(3, 1))
    term = HeadingDrift(SimpleNamespace(params={}), env)
    robot = SimpleNamespace(name="robot")

    def step(n):
        for _ in range(n):
            heading.copy_(math.atan2(0, 1) + torch.remainder(heading + rate * 0.02 + math.pi, 2 * math.pi) - math.pi)
            cost = term(env, "base_velocity", settle_s=1.0, half_cost_rad=0.15, asset_cfg=robot)
        return cost

    assert torch.equal(step(49), torch.zeros(3))  # still settling
    cost = step(50 + 250)
    since = term.elapsed - term.reference_time
    torch.testing.assert_close(since, torch.full((3,), 5.96), atol=0.021, rtol=0)
    expected = torch.tensor([0.05, 0.0, 0.1]) * since
    torch.testing.assert_close(term.error, expected, atol=2e-3, rtol=0)
    torch.testing.assert_close(cost, expected.square() / (0.15**2 + expected.square()), atol=2e-3, rtol=0)
    torch.testing.assert_close(heading_error_obs(env)[:, 0], term.error)
    # Errors wrap: world 2 gains 0.1 rad/s, so past pi it reads as 2*pi less.
    step(1500)
    gained = 0.1 * (term.elapsed[2] - term.reference_time[2]).item()
    assert gained > math.pi and abs(term.error[2].item() - (gained - 2 * math.pi)) < 5e-3
    # A new command restarts the settle window; a reset clears only the chosen worlds.
    cmd[0, 0] = 0.3
    assert step(1)[0] == 0 and term.error[0] == 0 and term.error[2] != 0
    term.reset(torch.tensor([2]))
    assert term.error[2] == 0 and term.elapsed[2] == 0 and term.elapsed[1] > 0
