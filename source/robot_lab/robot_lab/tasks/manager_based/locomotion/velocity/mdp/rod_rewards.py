"""Rewards for the welded, vertical Go2 back rod."""

import math

import torch

from isaaclab.managers import ManagerTermBase, SceneEntityCfg
from isaaclab.utils.math import quat_apply, quat_apply_inverse, wrap_to_pi, yaw_quat


def _tip_velocity_error(env, rod_cfg, command_name):
    """Return planar tip velocity minus its commanded rigid-body velocity, in world axes."""
    data = env.scene[rod_cfg.name].data
    body = rod_cfg.body_ids[0]
    # The URDF weld frame is at deck height, and the cylinder COM is halfway up the rod.
    com_to_tip_b = torch.zeros_like(data.body_com_pos_b.torch[:, body])
    com_to_tip_b[:, 2] = data.body_com_pos_b.torch[:, body, 2]
    com_to_tip_w = quat_apply(data.body_link_quat_w.torch[:, body], com_to_tip_b)
    tip_vel_w = data.body_com_lin_vel_w.torch[:, body] + torch.cross(
        data.body_com_ang_vel_w.torch[:, body], com_to_tip_w, dim=-1
    )
    base_to_tip_w = (data.body_com_pos_w.torch[:, body] - data.root_link_pos_w.torch) + com_to_tip_w

    command = env.command_manager.get_command(command_name)
    planar_b = torch.zeros_like(command)
    planar_b[:, :2] = command[:, :2]
    target_xy = quat_apply(yaw_quat(data.root_link_quat_w.torch), planar_b)[:, :2]
    turn_xy = torch.stack((-base_to_tip_w[:, 1], base_to_tip_w[:, 0]), dim=-1)
    return tip_vel_w[:, :2] - target_xy - command[:, 2:3] * turn_xy


def _speed_score(error, half_score_speed):
    return 1.0 / (1.0 + error.square().sum(dim=-1) / half_score_speed**2)


def _upright(env, rod_cfg):
    return (-env.scene[rod_cfg.name].data.projected_gravity_b.torch[:, 2]).clamp(0.0, 1.0)


def track_rod_tip_velocity(env, rod_cfg: SceneEntityCfg, command_name: str, half_score_speed: float):
    """Track the commanded planar twist at the tip, in world axes."""
    return _upright(env, rod_cfg) * _speed_score(_tip_velocity_error(env, rod_cfg, command_name), half_score_speed)


def rod_tip_tilt_cost(env, rod_cfg: SceneEntityCfg, tolerance_m: float, softness_m: float):
    """Squared displacement from the upright tip around its own mount, with a deadband and bounded cost."""
    data = env.scene[rod_cfg.name].data
    length = 2.0 * data.body_com_pos_b.torch[:, rod_cfg.body_ids[0], 2]
    # The rod is welded parallel to base +Z. The squared chord is 2 L² (1 - cos(tilt)).
    displacement_sq = 2.0 * length.square() * (1.0 + data.projected_gravity_b.torch[:, 2])
    excess_sq = (displacement_sq - tolerance_m**2).clamp_min(0.0)
    return excess_sq / (softness_m**2 + excess_sq)


def predictive_rod_tilt_cost(env, rod_cfg, command_name, horizon_s, tolerance_m, softness_m):
    """Blend current and first-order predicted tip displacement in the commanded yaw frame."""
    data = env.scene[rod_cfg.name].data
    body = rod_cfg.body_ids[0]
    vertical = torch.zeros_like(data.body_com_pos_b.torch[:, body])
    vertical[:, 2] = 2.0 * data.body_com_pos_b.torch[:, body, 2]
    rod_w = quat_apply(data.body_link_quat_w.torch[:, body], vertical)
    omega = data.body_com_ang_vel_w.torch[:, body].clone()
    omega[:, 2] -= env.command_manager.get_command(command_name)[:, 2]
    displacement = rod_w - vertical
    predicted = displacement + horizon_s * torch.cross(omega, rod_w, dim=-1)
    displacement_sq = 0.5 * (displacement.square().sum(-1) + predicted.square().sum(-1))
    excess_sq = (displacement_sq - tolerance_m**2).clamp_min(0.0)
    return excess_sq / (softness_m**2 + excess_sq)


class StrideVelocityTracking(ManagerTermBase):
    """Score instantaneous error and an exponential average of signed planar tracking error."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.mean_error = torch.zeros(env.num_envs, 2, device=env.device)
        self.fresh = torch.ones(env.num_envs, 1, dtype=torch.bool, device=env.device)

    def reset(self, env_ids=None):
        self.fresh[slice(None) if env_ids is None else env_ids] = True

    def __call__(self, env, rod_cfg, command_name, half_score_speed, mean_half_score_speed, time_constant_s):
        error = _tip_velocity_error(env, rod_cfg, command_name)
        alpha = -math.expm1(-env.step_dt / time_constant_s)
        self.mean_error.copy_(torch.where(self.fresh, error, torch.lerp(self.mean_error, error, alpha)))
        self.fresh.fill_(False)
        score_now = _speed_score(error, half_score_speed)
        score_mean = _speed_score(self.mean_error, mean_half_score_speed)
        return _upright(env, rod_cfg) * (0.5 * score_now + 0.5 * score_mean)


class TurnRateBias(ManagerTermBase):
    """Bounded cost on signed yaw-rate bias during each constant command whose yaw rate is at least min_rate.

    The default min_rate covers turn commands only; min_rate=0 also covers heading drift on straight commands.
    moving_only skips zero commands, where the yaw-tracking and stand-still terms already apply.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.mean_error = torch.zeros(env.num_envs, device=env.device)
        self.last_command = torch.full_like(self.mean_error, torch.nan)

    def reset(self, env_ids=None):
        self.last_command[slice(None) if env_ids is None else env_ids] = torch.nan

    def __call__(self, env, command_name, time_constant_s, half_cost_rate, min_rate=0.15, moving_only=False):
        target = env.command_manager.get_command(command_name)[:, 2]
        error = env.scene["robot"].data.root_link_ang_vel_w.torch[:, 2] - target
        alpha = -math.expm1(-env.step_dt / time_constant_s)
        self.mean_error.copy_(torch.where(target != self.last_command, error, torch.lerp(self.mean_error, error, alpha)))
        self.last_command.copy_(target)
        squared = self.mean_error.square()
        charged = target.abs() >= min_rate
        if moving_only:
            charged &= _moving(env, command_name)
        return charged * squared / (half_cost_rate**2 + squared)


class HeadingDrift(ManagerTermBase):
    """Bounded cost on heading lost against the command since the command settled.

    The actor sees only its yaw rate, under +-0.2 rad/s of sensor noise and a +-0.5 rad/s gait oscillation, so a
    steady 0.05 rad/s bias is invisible per step; it turned 51040 by up to 33 deg and 51044 by up to 57 deg over
    10 s of straight walking in MuJoCo. TurnRateBias's 0.35 s average is dominated by the gait oscillation. Here
    the reference heading is taken settle_s after each command change, the target then turns at the commanded
    rate, and the cost is e^2 / (half_cost_rad^2 + e^2) on the wrapped error e. The error is also published as
    env.go2_heading_error for heading_error_obs, so the critic can see what the actor cannot.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        n = env.num_envs
        self.reference = torch.zeros(n, device=env.device)
        self.reference_time = torch.zeros(n, device=env.device)
        self.elapsed = torch.zeros(n, device=env.device)
        self.last_command = torch.full((n, 3), torch.nan, device=env.device)
        self.error = torch.zeros(n, device=env.device)
        env.go2_heading_error = self.error

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.last_command[ids] = torch.nan
        self.elapsed[ids] = 0.0
        self.error[ids] = 0.0

    def __call__(self, env, command_name, settle_s, half_cost_rad, asset_cfg=SceneEntityCfg("robot")):
        command = env.command_manager.get_command(command_name)
        heading = env.scene[asset_cfg.name].data.heading_w.torch
        changed = (command != self.last_command).any(dim=-1)
        self.last_command.copy_(command)
        self.elapsed.copy_(torch.where(changed, 0.0, self.elapsed + env.step_dt))
        settled = self.elapsed >= settle_s
        first = settled & (self.elapsed - env.step_dt < settle_s)
        self.reference.copy_(torch.where(first, heading, self.reference))
        self.reference_time.copy_(torch.where(first, self.elapsed, self.reference_time))
        target = self.reference + command[:, 2] * (self.elapsed - self.reference_time)
        self.error.copy_(torch.where(settled, wrap_to_pi(heading - target), 0.0))
        squared = self.error.square()
        return squared / (half_cost_rad**2 + squared)


def heading_error_obs(env):
    """Critic-only: HeadingDrift's current error (rad), zero before the reward manager exists."""
    error = getattr(env, "go2_heading_error", None)
    if error is None:
        return torch.zeros(env.num_envs, 1, device=env.device)
    return error.unsqueeze(-1)


def _moving(env, command_name):
    cmd = env.command_manager.get_command(command_name)
    return cmd[:, :2].norm(dim=-1) + cmd[:, 2].abs() > .1


def _log_episode_mean(env, key, total, count, env_ids, min_count):
    """Log the mean of total/count over the reset worlds whose count reached min_count."""
    ids = slice(None) if env_ids is None else env_ids
    total, count = total[ids], count[ids]
    valid = count >= min_count
    if valid.any():
        env.extras.setdefault("log", {})[key] = (total[valid] / count[valid]).mean()


class TrunkHeightFloor(ManagerTermBase):
    """Bounded cost on trunk height below a floor on flat ground, at stand and in motion.

    Also logs each finished episode's mean trunk height while a motion command is active.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.height_time = torch.zeros(env.num_envs, device=env.device)
        self.moving_time = torch.zeros_like(self.height_time)

    def reset(self, env_ids=None):
        _log_episode_mean(self._env, "Metrics/gait/moving_trunk_height_m", self.height_time, self.moving_time,
                          env_ids, 1.0)
        ids = slice(None) if env_ids is None else env_ids
        self.height_time[ids] = 0
        self.moving_time[ids] = 0

    def __call__(self, env, command_name, floor_m, softness_m, asset_cfg=SceneEntityCfg("robot")):
        height = env.scene[asset_cfg.name].data.root_link_pos_w.torch[:, 2] - env.scene.env_origins[:, 2]
        moving_dt = _moving(env, command_name) * env.step_dt
        self.height_time += moving_dt * height
        self.moving_time += moving_dt
        excess_sq = (floor_m - height).clamp_min(0.0).square()
        return excess_sq / (softness_m**2 + excess_sq)


LEGS = ("FL", "FR", "RL", "RR")


class KneeHeightFloor(ManagerTermBase):
    """Sum over legs of a bounded cost on knee-joint height below a floor on flat ground.

    The knee is the calf link origin. Logs each finished episode's mean lowest-knee height while a
    motion command is active.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        asset = cfg.params.get("asset_cfg", SceneEntityCfg("robot"))
        self.knees = env.scene[asset.name].find_bodies([f"{leg}_calf" for leg in LEGS], preserve_order=True)[0]
        self.height_time = torch.zeros(env.num_envs, device=env.device)
        self.moving_time = torch.zeros_like(self.height_time)

    def reset(self, env_ids=None):
        _log_episode_mean(self._env, "Metrics/gait/moving_lowest_knee_m", self.height_time, self.moving_time,
                          env_ids, 1.0)
        ids = slice(None) if env_ids is None else env_ids
        self.height_time[ids] = 0
        self.moving_time[ids] = 0

    def __call__(self, env, command_name, floor_m, softness_m, asset_cfg=SceneEntityCfg("robot")):
        knee = env.scene[asset_cfg.name].data.body_link_pos_w.torch[:, self.knees, 2]
        height = knee - env.scene.env_origins[:, 2:3]
        moving_dt = _moving(env, command_name) * env.step_dt
        self.height_time += moving_dt * height.amin(-1)
        self.moving_time += moving_dt
        excess_sq = (floor_m - height).clamp_min(0.0).square()
        return (excess_sq / (softness_m**2 + excess_sq)).sum(-1)


class LegGroundContact(ManagerTermBase):
    """Number of legs whose thigh or shank presses on the ground with more than threshold_n.

    Foot-only terms (slip, swing clearance) cannot see a knee that drags. Logs each finished
    episode's fraction of moving time with at least one leg touching.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        sensor = env.scene.sensors[cfg.params["sensor_name"]]
        groups = [sensor.find_sensors(f"{leg}_(thigh|calf|calflower|calflower1)")[0] for leg in LEGS]
        if any(len(ids) < 2 for ids in groups):
            raise ValueError(f"Expected thigh and calf contact bodies per leg, got {groups}")
        width = max(map(len, groups))
        # Pad short groups with a repeat of their own first body.
        self.bodies = torch.tensor([ids + ids[:1] * (width - len(ids)) for ids in groups], device=env.device)
        self.contact_time = torch.zeros(env.num_envs, device=env.device)
        self.moving_time = torch.zeros_like(self.contact_time)

    def reset(self, env_ids=None):
        _log_episode_mean(self._env, "Metrics/gait/moving_leg_contact_frac", self.contact_time, self.moving_time,
                          env_ids, 1.0)
        ids = slice(None) if env_ids is None else env_ids
        self.contact_time[ids] = 0
        self.moving_time[ids] = 0

    def __call__(self, env, sensor_name, command_name, threshold_n=1.0):
        history = env.scene.sensors[sensor_name].data.net_normal_forces_w_history.torch
        force = history[:, :, self.bodies.flatten()].norm(dim=-1).amax(dim=1).view(-1, *self.bodies.shape)
        touching = (force > threshold_n).any(-1)
        moving_dt = _moving(env, command_name) * env.step_dt
        self.contact_time += moving_dt * touching.any(-1)
        self.moving_time += moving_dt
        return touching.sum(-1).float()


class StanceShankFloor(ManagerTermBase):
    """Sum over loaded feet of a bounded cost on shank pitch below floor_deg above horizontal.

    The shank runs from the knee (calf link origin) to the foot link origin. Only legs whose foot
    carries more than threshold_n count, so the swing tuck is free. With the foot on flat ground the
    knee sits 2.2 + 21.3 sin(angle) cm up. Logs each finished episode's mean rear-shank angle over
    loaded rear feet while a motion command is active. rear_only=True charges only the rear legs: on the
    front legs the cheap way to steepen the shank is to step back under the knee, which 48605 did.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        robot = env.scene[cfg.params.get("asset_cfg", SceneEntityCfg("robot")).name]
        self.knees = robot.find_bodies([f"{leg}_calf" for leg in LEGS], preserve_order=True)[0]
        self.feet = robot.find_bodies([f"{leg}_foot" for leg in LEGS], preserve_order=True)[0]
        sensor = env.scene.sensors[cfg.params["sensor_name"]]
        groups = [sensor.find_sensors(f"{leg}_foot")[0] for leg in LEGS]
        if any(len(ids) != 1 for ids in groups):
            raise ValueError(f"Expected one foot contact body per leg, got {groups}")
        self.foot_sensors = [ids[0] for ids in groups]
        self.angle_time = torch.zeros(env.num_envs, device=env.device)
        self.stance_time = torch.zeros_like(self.angle_time)

    def reset(self, env_ids=None):
        _log_episode_mean(self._env, "Metrics/gait/rear_stance_shank_deg", self.angle_time, self.stance_time,
                          env_ids, 0.5)
        ids = slice(None) if env_ids is None else env_ids
        self.angle_time[ids] = 0
        self.stance_time[ids] = 0

    def __call__(self, env, sensor_name, command_name, floor_deg, softness_deg, threshold_n=1.0,
                 asset_cfg=SceneEntityCfg("robot"), rear_only=False):
        pos = env.scene[asset_cfg.name].data.body_link_pos_w.torch
        shank = pos[:, self.feet] - pos[:, self.knees]
        angle = torch.rad2deg(torch.atan2(-shank[..., 2], shank[..., :2].norm(dim=-1)))
        history = env.scene.sensors[sensor_name].data.net_normal_forces_w_history.torch
        loaded = history[:, :, self.foot_sensors].norm(dim=-1).amax(dim=1) > threshold_n
        rear_dt = (loaded[:, 2:] & _moving(env, command_name)[:, None]) * env.step_dt
        self.angle_time += (rear_dt * angle[:, 2:]).sum(-1)
        self.stance_time += rear_dt.sum(-1)
        excess_sq = (floor_deg - angle).clamp_min(0.0).square()
        cost = loaded * excess_sq / (softness_deg**2 + excess_sq)
        return (cost[:, 2:] if rear_only else cost).sum(-1)


class StanceFootReach(ManagerTermBase):
    """Bounded cost, once per finished stance, on how far fore-aft its foot sat from the hip on average.

    48605 onward walked with the front feet 9-10 cm behind the front hips (r53 about 3 cm, 48014 within 2 cm):
    the stance shank floor covered the front legs, and stepping back under the knee steepens a front shank.
    Front and rear feet then stood about 26 cm apart, against 33-38 cm for r53. The offset is the stance mean
    in the trunk frame, so a long stride sweeping past the hip is not charged. The cost is weighted by the
    stance time (capped at 0.25 s), so stepping faster does not change the total per second.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        robot = env.scene[cfg.params.get("asset_cfg", SceneEntityCfg("robot")).name]
        self.hips = robot.find_bodies([f"{leg}_hip" for leg in LEGS], preserve_order=True)[0]
        self.feet = robot.find_bodies([f"{leg}_foot" for leg in LEGS], preserve_order=True)[0]
        sensor = env.scene.sensors[cfg.params["sensor_name"]]
        groups = [sensor.find_sensors(f"{leg}_foot")[0] for leg in LEGS]
        if any(len(ids) != 1 for ids in groups):
            raise ValueError(f"Expected one foot contact body per leg, got {groups}")
        self.foot_sensors = [ids[0] for ids in groups]
        self.offset_time = torch.zeros(env.num_envs, 4, device=env.device)
        self.stance_time = torch.zeros_like(self.offset_time)
        # Per-episode diagnostics: front and rear mean stance offsets while moving.
        self.log_offset = torch.zeros(env.num_envs, 2, device=env.device)
        self.log_time = torch.zeros_like(self.log_offset)

    def reset(self, env_ids=None):
        for i, key in enumerate(("front", "rear")):
            _log_episode_mean(self._env, f"Metrics/gait/{key}_stance_foot_x_cm", 100 * self.log_offset[:, i],
                              self.log_time[:, i], env_ids, 0.5)
        ids = slice(None) if env_ids is None else env_ids
        for buffer in (self.offset_time, self.stance_time, self.log_offset, self.log_time):
            buffer[ids] = 0

    def __call__(self, env, sensor_name, command_name, tolerance_m, softness_m, threshold_n=1.0,
                 asset_cfg=SceneEntityCfg("robot")):
        data = env.scene[asset_cfg.name].data
        pos = data.body_link_pos_w.torch
        quat = data.root_link_quat_w.torch.unsqueeze(1).expand(-1, 4, -1)
        offset = quat_apply_inverse(quat, pos[:, self.feet] - pos[:, self.hips])[..., 0]
        history = env.scene.sensors[sensor_name].data.net_normal_forces_w_history.torch
        loaded = history[:, :, self.foot_sensors].norm(dim=-1).amax(dim=1) > threshold_n
        moving = _moving(env, command_name)[:, None]
        lifted = ~loaded & (self.stance_time > 0) & moving
        mean = self.offset_time / self.stance_time.clamp_min(1e-6)
        excess = (mean.abs() - tolerance_m).clamp_min(0.0)
        cost = excess.square() / (softness_m**2 + excess.square())
        total = (lifted * cost * self.stance_time.clamp(max=.25)).sum(-1) / env.step_dt
        dt = env.step_dt * (loaded & moving)
        self.log_offset += (dt * offset).view(-1, 2, 2).sum(-1)
        self.log_time += dt.view(-1, 2, 2).sum(-1)
        self.offset_time.copy_(torch.where(loaded, self.offset_time + env.step_dt * offset, 0.0))
        self.stance_time.copy_(torch.where(loaded, self.stance_time + env.step_dt, 0.0))
        return total


class SwingPeakClearance(ManagerTermBase):
    """Score each foot's peak sole clearance once per completed swing on flat ground."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.peak = torch.zeros(env.num_envs, 4, device=env.device)
        self.air_time = torch.zeros_like(self.peak)
        self.seen_ground = torch.zeros_like(self.peak, dtype=torch.bool)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.peak[ids] = 0
        self.air_time[ids] = 0
        self.seen_ground[ids] = False

    def _touchdown_reward(self, env, landed, score, active):
        return landed * score * self.air_time.clamp(max=.25) / env.step_dt

    def __call__(self, env, foot_cfg, command_name, target_m):
        data = env.scene[foot_cfg.name].data
        ids = foot_cfg.body_ids
        x, y, z, w = data.body_link_quat_w.torch[:, ids].unbind(-1)
        # The collision sphere center is at (-2, 0, 0) mm in each foot frame.
        center_z = data.body_link_pos_w.torch[:, ids, 2] - .004 * (x*z - w*y)
        height = center_z - env.scene.env_origins[:, 2:3] - .022
        moving = _moving(env, command_name).unsqueeze(-1)
        upright = (-data.projected_gravity_b.torch[:, 2] > .85).unsqueeze(-1)
        active = moving & upright
        air = (height > .001) & active & self.seen_ground
        landed = (height <= .001) & active & (self.air_time >= .04)
        score = (1 - (self.peak-target_m).abs() / target_m).clamp(0, 1)
        # Credit flight duration, capped to prevent long holds from earning extra return.
        reward = self._touchdown_reward(env, landed, score, active).mean(1)
        self.seen_ground.copy_(active & (self.seen_ground | (height <= .001)))
        self.air_time.copy_(torch.where(air, self.air_time+env.step_dt, 0.))
        self.peak.copy_(torch.where(air, torch.maximum(self.peak, height), 0.))
        return reward


class PacedSwingClearance(SwingPeakClearance):
    """Score clearance and the period between successive touchdowns of each foot."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.period_s = 1.0 / cfg.params["target_hz"]
        self.cadence_scale = 1.0
        self.elapsed = torch.zeros_like(self.peak)
        self.has_touchdown = torch.zeros_like(self.seen_ground)
        # Per-episode training diagnostics, comparable with the MuJoCo complete-swing measurement.
        self.active_time = torch.zeros(env.num_envs, device=env.device)
        self.cycles = torch.zeros_like(self.active_time)
        self.landings = torch.zeros_like(self.active_time)
        self.apex_sum = torch.zeros_like(self.active_time)

    def reset(self, env_ids=None):
        # Per foot: completed touchdown-to-touchdown cycles per second of active, upright motion.
        _log_episode_mean(self._env, "Metrics/gait/swing_hz", self.cycles / 4, self.active_time, env_ids, 2.0)
        _log_episode_mean(self._env, "Metrics/gait/swing_apex_mm", 1000 * self.apex_sum, self.landings, env_ids, 4)
        super().reset(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        self.elapsed[ids] = 0
        self.has_touchdown[ids] = False
        for buffer in (self.active_time, self.cycles, self.landings, self.apex_sum):
            buffer[ids] = 0

    def __call__(self, env, foot_cfg, command_name, target_m, target_hz, initial_hz, ramp_steps):
        progress = min(1.0, env.common_step_counter / max(1, ramp_steps))
        self.period_s = 1.0 / (initial_hz + progress * (target_hz - initial_hz))
        self.cadence_scale = .25 + .75 * progress
        return super().__call__(env, foot_cfg, command_name, target_m)

    def _touchdown_reward(self, env, landed, score, active):
        clearance = super()._touchdown_reward(env, landed, score, active)
        period = self.elapsed + env.step_dt
        complete = landed & self.has_touchdown
        self.active_time += active[:, 0] * env.step_dt
        self.cycles += complete.sum(-1)
        self.landings += landed.sum(-1)
        self.apex_sum += (landed * self.peak).sum(-1)
        # Broad linear shaping gives the fast parent feedback even far from 2 Hz.
        relative_error = (period / self.period_s - 1.0).abs()
        timing = (1.0 - relative_error).clamp_min(0)
        # Time-weight the bonus so cycling faster cannot collect it more often.
        bonus = period.clamp(max=self.period_s) * timing * score
        cadence = complete * self.cadence_scale * bonus / env.step_dt
        self.elapsed.copy_(torch.where(active & ~landed, period.clamp(max=2*self.period_s), 0.))
        self.has_touchdown.copy_(active & (self.has_touchdown | landed))
        return clearance + cadence
