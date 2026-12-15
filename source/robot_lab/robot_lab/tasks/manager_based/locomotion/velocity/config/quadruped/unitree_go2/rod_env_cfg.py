"""Go2 flat locomotion with a back-mounted rod, welded or loosely clamped."""

import math
from dataclasses import replace
from pathlib import Path

from isaaclab.actuators import DelayedPDActuatorCfg, ImplicitActuatorCfg
from isaaclab.envs import mdp as isaac_mdp
from isaaclab.managers import (
    EventTermCfg,
    ObservationGroupCfg,
    ObservationTermCfg,
    RewardTermCfg,
    SceneEntityCfg,
    TerminationTermCfg,
)
from isaaclab.sim import MultiAssetSpawnerCfg
from isaaclab.utils import configclass

from robot_lab.assets.go2_rod import ROD_MOUNT_ARMATURE, ROD_MOUNT_JOINTS, rod_dimensions, rod_urdf
from robot_lab.tasks.manager_based.locomotion.velocity.mdp import nonfinite_guard, rod_rewards
from robot_lab.tasks.manager_based.locomotion.velocity.mdp.actuator_delay import randomize_native_delay

from .r48_env_cfg import UnitreeGo2R48SCTEnvCfg


@configclass
class UnitreeGo2NoRodEnvCfg(UnitreeGo2R48SCTEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        # The RC4 normalizer consumed 1,572,864,000 samples over 8000 updates of 24 steps.
        self.scene.num_envs = 8192
        # Tilted resets and rod/ground contact can exceed the flat task's 65 constraint rows.
        solver = self.sim.physics.newton_mjwarp.solver_cfg
        solver.njmax = 256
        solver.nconmax = 64
        self.sim.physics.default = self.sim.physics.newton_mjwarp
        legs = self.scene.robot.actuators["legs"]
        legs.stiffness = {".*_hip_joint": 30.0, ".*_thigh_joint": 30.0, ".*_calf_joint": 40.0}
        legs.damping = {".*_hip_joint": 1.5, ".*_thigh_joint": 1.5, ".*_calf_joint": 2.0}


@configclass
class UnitreeGo2RodEnvCfg(UnitreeGo2NoRodEnvCfg):
    compliant_rod_mount: bool = False
    """Hinge the rod about the trunk x and y axes (rod_urdf compliant=True); subclasses supply the spring."""

    def __post_init__(self):
        super().__post_init__()
        robot = self.scene.robot
        spawn = robot.spawn
        source = Path(spawn.asset_path)
        variants = [replace(spawn, asset_path=str(rod_urdf(source, *dims, compliant=self.compliant_rod_mount)))
                    for dims in self.rod_variants()]
        robot.spawn = MultiAssetSpawnerCfg(
            assets_cfg=variants, activate_contact_sensors=spawn.activate_contact_sensors, random_choice=False
        )
        # Each rod already has its own sampled mass and corresponding inertia.
        self.events.randomize_rigid_body_mass_others.params["asset_cfg"].body_names = [r"^(?!.*base|back_rod$).*"]

    def rod_variants(self) -> list[tuple[float, float, float, float]]:
        """(length, mass, mount x, mount y) per spawned asset; each fills a contiguous block of environments."""
        return rod_dimensions()


@configclass
class UnitreeGo2RodTrackingEnvCfg(UnitreeGo2RodEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.rewards.rod_tip_velocity = RewardTermCfg(
            func=rod_rewards.track_rod_tip_velocity,
            weight=1.0,
            params={
                "rod_cfg": SceneEntityCfg("robot", body_names="back_rod"),
                "command_name": "base_velocity",
                "half_score_speed": 0.6,
            },
        )
        self.rewards.rod_tip_tilt = RewardTermCfg(
            func=rod_rewards.rod_tip_tilt_cost,
            weight=-0.4,
            params={"rod_cfg": SceneEntityCfg("robot", body_names="back_rod"), "tolerance_m": 0.20, "softness_m": 0.35},
        )


@configclass
class UnitreeGo2RodPredictiveEnvCfg(UnitreeGo2RodTrackingEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        term = self.rewards.rod_tip_tilt
        term.func = rod_rewards.predictive_rod_tilt_cost
        term.params.update(command_name="base_velocity", horizon_s=0.20)


@configclass
class UnitreeGo2RodStrideEnvCfg(UnitreeGo2RodTrackingEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        term = self.rewards.rod_tip_velocity
        term.func = rod_rewards.StrideVelocityTracking
        term.params.update(mean_half_score_speed=0.25, time_constant_s=0.35)


@configclass
class UnitreeGo2RodContinueEnvCfg(UnitreeGo2RodStrideEnvCfg):
    """Continue from the final Stride policy with its post-60k contact settings."""

    def __post_init__(self):
        super().__post_init__()
        self.terminations.illegal_contact.params["threshold"] = math.inf
        self.rewards.is_terminated.weight = 0.0
        self.curriculum.contact_termination = None


def command_age(env):
    term = env.command_manager.get_term("base_velocity")
    interval, upper = term.cfg.resampling_time_range
    if interval != upper:
        raise ValueError("Command age requires a fixed resampling interval")
    return (interval - term.time_left).unsqueeze(-1)


@configclass
class CommandTimingCfg(ObservationGroupCfg):
    age = ObservationTermCfg(func=command_age)


@configclass
class UnitreeGo2RodQuietEnvCfg(UnitreeGo2RodContinueEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.observations.command_timing = CommandTimingCfg()


@configclass
class UnitreeGo2RodYawEnvCfg(UnitreeGo2RodContinueEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.rewards.turn_rate_bias = RewardTermCfg(
            func=rod_rewards.TurnRateBias,
            weight=-0.4,
            params={"command_name": "base_velocity", "time_constant_s": 0.35, "half_cost_rate": 0.2},
        )


@configclass
class UnitreeGo2RodLiftEnvCfg(UnitreeGo2RodQuietEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        # Replace the old link-height / horizontal-velocity cost with a sole-peak objective.
        self.rewards.feet_clearance_cost = None
        self.rewards.swing_peak_clearance = RewardTermCfg(
            func=rod_rewards.SwingPeakClearance,
            weight=4.0,
            params={"foot_cfg": SceneEntityCfg("robot", body_names=".*_foot"),
                    "command_name": "base_velocity", "target_m": .036},
        )


@configclass
class UnitreeGo2RodPacedEnvCfg(UnitreeGo2RodLiftEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        term = self.rewards.swing_peak_clearance
        term.func = rod_rewards.PacedSwingClearance
        # The final 47562 checkpoint used a CLI override of 43 mm.
        # Ramp over 250 PPO updates of 24 control steps, then hold 2 Hz.
        term.params.update(target_m=.043, target_hz=2.0, initial_hz=4.0, ramp_steps=6000)
        self.rewards.swing_peak_bonus = None


@configclass
class UnitreeGo2RodSlowEnvCfg(UnitreeGo2RodPacedEnvCfg):
    """Continue the cadence run with the deployed joint-target filter in the PPO loop."""

    def __post_init__(self):
        super().__post_init__()
        from robot_lab.tasks.manager_based.locomotion.velocity.mdp.paced_actions import PacedJointPositionActionCfg

        parent = self.actions.joint_pos
        self.actions.joint_pos = PacedJointPositionActionCfg(
            asset_name=parent.asset_name, joint_names=parent.joint_names, scale=parent.scale, clip=parent.clip,
            preserve_order=parent.preserve_order, use_default_offset=parent.use_default_offset, offset=parent.offset,
        )
        # Feed the filtered action back into both observations, as in the exported policy.
        for group in (self.observations.policy, self.observations.critic):
            group.actions.params["action_name"] = "joint_pos"
        self.rewards.swing_peak_clearance.params.update(initial_hz=2.0, ramp_steps=1)
        self.rewards.rod_tip_velocity.weight = 2.5
        self.rewards.rod_tip_tilt.weight = -0.8


def add_trunk_height_floor(cfg):
    """Stop the cadence and rod terms from buying stability with a crouch.

    47562 walked with its trunk at 0.26-0.28 m in MuJoCo. Every 2 Hz checkpoint walked at 0.18-0.21 m
    with the calves near -2.4 rad, because no term held trunk height and the walking posture tolerance
    is loose. Cost is 0.04 at 0.25 m, 0.39 at 0.22 m and 0.72 at 0.18 m, bounded by 1 after a fall.
    """
    cfg.rewards.trunk_height_floor = RewardTermCfg(
        func=rod_rewards.TrunkHeightFloor,
        weight=-5.0,
        params={"command_name": "base_velocity", "floor_m": 0.26, "softness_m": 0.05},
    )


@configclass
class UnitreeGo2RodUprightEnvCfg(UnitreeGo2RodSlowEnvCfg):
    """RodSlow (2 Hz, filtered joint targets) with the trunk-height floor."""

    def __post_init__(self):
        super().__post_init__()
        add_trunk_height_floor(self)


@configclass
class UnitreeGo2RodTrot3EnvCfg(UnitreeGo2RodPacedEnvCfg):
    """A 3 Hz paced trot with the trunk-height floor and no joint-target filter.

    Starts from the upright 47562 policy, which stepped at about 5 Hz, and ramps the target to 3 Hz
    over 300 PPO updates of 24 control steps.
    """

    def __post_init__(self):
        super().__post_init__()
        self.rewards.swing_peak_clearance.params.update(target_hz=3.0, initial_hz=5.0, ramp_steps=7200)
        add_trunk_height_floor(self)


@configclass
class UnitreeGo2RodStraightEnvCfg(UnitreeGo2RodUprightEnvCfg):
    """RodUpright with a heading-drift cost on every command, including straight walking.

    The 47885 policy turned at about -0.1 to -0.2 rad/s under 0.4-0.6 m/s forward commands. The
    yaw-tracking reward (variance 0.5) charged only about 7% of its value for that.
    """

    def __post_init__(self):
        super().__post_init__()
        self.rewards.turn_rate_bias = RewardTermCfg(
            func=rod_rewards.TurnRateBias,
            weight=-1.0,
            params={"command_name": "base_velocity", "time_constant_s": 0.35, "half_cost_rate": 0.1, "min_rate": 0.0},
        )


def add_knee_guard(cfg, contact_weight, knee_weight):
    """Stop the policy from walking on its knees.

    47885 and 47896 walked at 0.2-0.6 m/s with the right-rear knee 1.3 cm above the floor and its calf
    on the ground 80-100% of the time in MuJoCo. Nothing charged it: no non-foot contact term, the
    base-only contact termination is off, and slip only looks at feet. 47562 kept every knee at or
    above 8.8 cm while walking. The floor cost per leg is 0.1 at 7 cm, 0.5 at 5 cm and 0.83 at 1.3 cm.
    """
    cfg.rewards.leg_ground_contact = RewardTermCfg(
        func=rod_rewards.LegGroundContact,
        weight=contact_weight,
        params={"sensor_name": "contact_forces", "command_name": "base_velocity", "threshold_n": 1.0},
    )
    cfg.rewards.knee_height_floor = RewardTermCfg(
        func=rod_rewards.KneeHeightFloor,
        weight=knee_weight,
        params={"command_name": "base_velocity", "floor_m": 0.08, "softness_m": 0.03},
    )


@configclass
class UnitreeGo2RodKneeEnvCfg(UnitreeGo2RodStraightEnvCfg):
    """RodStraight with the knee guard, and the drift cost only on motion commands.

    Charging drift at stand (47896) raised standing takeoffs from 0.03 to 0.14 per foot per second.
    """

    def __post_init__(self):
        super().__post_init__()
        add_knee_guard(self, contact_weight=-2.0, knee_weight=-1.5)
        self.rewards.turn_rate_bias.params["moving_only"] = True


@configclass
class UnitreeGo2RodKneeFirmEnvCfg(UnitreeGo2RodKneeEnvCfg):
    """RodKnee with both knee-guard weights doubled."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.leg_ground_contact.weight = -4.0
        self.rewards.knee_height_floor.weight = -3.0


def add_shank_floor(cfg, weight):
    """Keep loaded shanks off the horizontal.

    48014 walked at 0.2-0.6 m/s with its rear shanks 18-24 deg above horizontal in stance (p5 13-16 deg)
    and its rear feet 6-9 cm ahead of the hips; 47562 held 25-29 deg and 3-5 cm, and the Go2 default
    pose is 38 deg. The knee floor cannot see it because those knees still clear 8 cm. The cost per
    loaded leg is 0.2 at 25 deg, 0.5 at 20 deg and 0.69 at 15 deg; the swing tuck is free.
    """
    cfg.rewards.stance_shank_floor = RewardTermCfg(
        func=rod_rewards.StanceShankFloor,
        weight=weight,
        params={"sensor_name": "contact_forces", "command_name": "base_velocity", "floor_deg": 30.0,
                "softness_deg": 10.0},
    )


@configclass
class UnitreeGo2RodShankEnvCfg(UnitreeGo2RodKneeFirmEnvCfg):
    """RodKneeFirm with the stance shank floor."""

    def __post_init__(self):
        super().__post_init__()
        add_shank_floor(self, weight=-1.5)


@configclass
class UnitreeGo2RodShankFirmEnvCfg(UnitreeGo2RodShankEnvCfg):
    """RodShank with the shank-floor weight doubled."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.stance_shank_floor.weight = -3.0


# Bare-Go2 stand-ins: a 4-6 cm, 8-12 g stub keeps the back_rod body (and the rod terms) while carrying no load.
NO_ROD_STUBS = [(0.04 + 0.0025 * i, 0.008 + 0.0005 * i, 0.0, 0.0) for i in range(8)]


@configclass
class UnitreeGo2RodDelayEnvCfg(UnitreeGo2RodShankFirmEnvCfg):
    """RodShankFirm for the real robot: actuation delay, robots without the rod, smoothing at every command.

    In MuJoCo 48605 shook at zero command (joint targets jumping 0.38 rad per step with sensor noise and 20 ms
    delay; r53 0.06) because the smoothing switched off below 0.05 and only 2% of episodes practised standing.
    Without the rod it shook even with exact sensing, and at 20 ms it fell in 10 of 48 trials. Keeping the
    smoothing on at stop fixed both there, so training now does the same (rl_sar threshold -1).
    """

    max_delay_steps: int = 4
    """Largest actuation lag in 5 ms physics steps; each robot draws 0..max at reset."""

    def rod_variants(self) -> list[tuple[float, float, float, float]]:
        # 17 rods and 8 stubs, each a contiguous block of worlds: the last 8/25 = 32% carry no rod.
        return rod_dimensions() + NO_ROD_STUBS

    def __post_init__(self):
        super().__post_init__()
        assert self.sim.use_newton_actuators, "Native actuation delay needs Newton actuators"
        legs = self.scene.robot.actuators["legs"].to_dict()
        legs.pop("class_type")
        self.scene.robot.actuators["legs"] = DelayedPDActuatorCfg(**legs, min_delay=0, max_delay=self.max_delay_steps)
        self.events.r8_no_delay_check = None  # R8 asserts the delay is absent
        self.events.action_delay = EventTermCfg(
            func=randomize_native_delay,
            mode="reset",
            params={"asset_cfg": SceneEntityCfg("robot"), "delay_steps": tuple(range(self.max_delay_steps + 1)),
                    "require_dc_motor": False},
        )
        self.actions.joint_pos.command_threshold = -1.0
        self.commands.base_velocity.rel_standing_envs = 0.1


@configclass
class UnitreeGo2RodDelayWideEnvCfg(UnitreeGo2RodDelayEnvCfg):
    """RodDelay with lags up to 30 ms."""

    max_delay_steps: int = 6


@configclass
class UnitreeGo2RodReachEnvCfg(UnitreeGo2RodDelayWideEnvCfg):
    """RodDelayWide with the feet back under the hips.

    On the robot (no rod) the front and rear feet walked close together. In MuJoCo 51016 put its front feet
    9-10 cm behind the front hips (front-to-rear stance gap 25-27 cm; r53 33-38 cm), which began with the
    shank floor in 48605 because it also covered the front legs. The floor now charges the rear legs only, and
    a stance foot-reach cost holds each foot's stance mean within 3 cm of its hip. tracking_scale multiplies
    the linear and rod-tip tracking rewards: 51016 reaches 0.51-0.54 m/s at 0.6 and 0.83-0.86 at 1.0 (r53 0.6, 1.0).
    """

    tracking_scale: float = 1.0

    def __post_init__(self):
        super().__post_init__()
        self.rewards.stance_shank_floor.params["rear_only"] = True
        self.rewards.stance_foot_reach = RewardTermCfg(
            func=rod_rewards.StanceFootReach,
            weight=-2.0,
            params={"sensor_name": "contact_forces", "command_name": "base_velocity", "tolerance_m": 0.03,
                    "softness_m": 0.03},
        )
        for name in ("track_lin_vel_xy_exp", "track_lin_vel_xy_wide", "rod_tip_velocity"):
            getattr(self.rewards, name).weight *= self.tracking_scale


@configclass
class UnitreeGo2RodReachTrackEnvCfg(UnitreeGo2RodReachEnvCfg):
    """RodReach with the tracking rewards doubled."""

    tracking_scale: float = 2.0


@configclass
class UnitreeGo2RodReachTrack3EnvCfg(UnitreeGo2RodReachEnvCfg):
    """RodReach with the tracking rewards tripled."""

    tracking_scale: float = 3.0


@configclass
class UnitreeGo2RodReachTrackRodOnlyEnvCfg(UnitreeGo2RodReachTrackEnvCfg):
    """RodReachTrack with every robot carrying the rod, to test whether the no-rod share costs tracking."""

    def rod_variants(self) -> list[tuple[float, float, float, float]]:
        return rod_dimensions()


LEG_JOINTS = ".*_(hip|thigh|calf)_joint"
"""The 12 leg joints in articulation order, as ".*" resolved before the rod hinges existed."""


@configclass
class UnitreeGo2RodWobbleEnvCfg(UnitreeGo2RodReachTrackEnvCfg):
    """RodReachTrack with a loosely clamped rod, a heading-drift cost and realistic leg-gain randomization.

    On the robot (2026-12-11) s60 (51040) walked toward the front-left or front-right instead of straight without
    the rod, and the rod's clamp wobbles at its base. In MuJoCo (10 s at 0.3-1.0 m/s, 15 ms delay, 4 seeds) each
    policy kept vy within 0.03 m/s but turned: 51040 +2 to +33 deg, 51044 -30 to -57 deg, 51016 +3 to +28 deg, r53
    +5 to +15 deg. Commands and rewards are in the body frame, so a steady turn costs almost nothing, and
    TurnRateBias's 0.35 s average mostly sees the gait's +-0.5 rad/s yaw oscillation. In the training simulator
    51040 turned too (10 s at 1.0 m/s, rod: mean +31 deg, 10th-90th percentile -38 to +106 deg across robots). With
    gain, encoder-bias and mass randomization off it still turned +17 to +38 deg: a left bias of the policy itself.
    Gain randomization alone set most of the spread (off: -4 to +60 deg): it scaled each joint's Kp and Kd
    independently by 0.5-2.0, so a robot's left and right legs could differ by 4x, which the actor cannot sense.

    The rod now hinges about the trunk x and y axes with a spring and damper drawn per robot at reset. The critic
    sees the heading error and the hinge state; the actor's 45 observations are unchanged, so rl_sar runs the
    exported policy as before. Leg gains vary by 0.8-1.25 per joint, the range of the peer's R32 notes. Leg-only
    terms that used every joint (critic joints, joint acceleration, joint limits, gain randomization) now select
    the legs explicitly. MJWarp gets 512 constraint rows per world (was 256): 51095, the first RodWobble run with
    a mirror loss at 40, needed 358 once its gait broke down, and the overflow turned into NaN observations.

    51096 (no mirror loss) stopped on NaN after about 260 M world-steps with a healthy policy. Stress runs found
    the same failure every 22-110 M world-steps on this plant and on the rigid-rod plant: an upside-down robot
    spun up by its own legs until the solver diverged (see mdp/nonfinite_guard.py). Such worlds now end as a
    time-out with that step's rewards cleared.
    """

    compliant_rod_mount: bool = True
    rod_mount_stiffness: tuple[float, float] = (40.0, 600.0)
    """N*m/rad per hinge, log-uniform per robot: 1.6-6.4 Hz with the 1.5 m, 480 g rod."""
    rod_mount_damping: tuple[float, float] = (0.3, 6.0)
    """N*m*s/rad per hinge, log-uniform per robot."""
    heading_drift_weight: float = -1.5
    leg_gain_scale: tuple[float, float] = (0.8, 1.25)
    """Per-joint Kp and Kd scale, uniform (RodReachTrack and earlier: 0.5-2.0)."""
    runaway_limits: tuple[float, float, float] = (20.0, 30.0, 100.0)
    """Root linear (m/s), root angular (rad/s) and leg joint (rad/s) speeds past which a world counts as diverged."""

    def __post_init__(self):
        super().__post_init__()
        self.sim.physics.newton_mjwarp.solver_cfg.njmax = 512
        robot = self.scene.robot
        robot.actuators["legs"].joint_names_expr = [LEG_JOINTS]
        # Implicit: the solver applies the spring and damper toward the default (zero) hinge angle.
        robot.actuators["rod_mount"] = ImplicitActuatorCfg(
            joint_names_expr=list(ROD_MOUNT_JOINTS),
            stiffness=150.0,
            damping=1.5,
            armature=ROD_MOUNT_ARMATURE,
            effort_limit_sim=100.0,
            velocity_limit_sim=20.0,
        )

        # A fresh SceneEntityCfg per term: each manager resolves (and fills in joint_ids on) its own copy.
        def legs():
            return SceneEntityCfg("robot", joint_names=LEG_JOINTS)

        def mount():
            return SceneEntityCfg("robot", joint_names=list(ROD_MOUNT_JOINTS), preserve_order=True)

        gains = self.events.randomize_actuator_gains.params
        gains.update(asset_cfg=legs(), stiffness_distribution_params=self.leg_gain_scale,
                     damping_distribution_params=self.leg_gain_scale)
        assert gains["operation"] == "scale"
        self.events.rod_mount_gains = EventTermCfg(
            func=isaac_mdp.randomize_actuator_gains,
            mode="reset",
            params={"asset_cfg": mount(), "stiffness_distribution_params": self.rod_mount_stiffness,
                    "damping_distribution_params": self.rod_mount_damping, "operation": "abs",
                    "distribution": "log_uniform"},
        )
        self.events.randomize_rigid_body_mass_others.params["asset_cfg"].body_names = [
            r"^(?!.*base|back_rod$|rod_gimbal$).*"
        ]
        for name in ("joint_acc_l2", "joint_pos_limits"):
            getattr(self.rewards, name).params["asset_cfg"] = legs()
        critic = self.observations.critic
        critic.joint_pos.params["asset_cfg"] = legs()
        critic.joint_vel.params["asset_cfg"] = legs()
        # Appended after the 48 inherited inputs; widen_critic_checkpoint.py pads the same 5 columns.
        critic.heading_error = ObservationTermCfg(func=rod_rewards.heading_error_obs)
        critic.rod_joint_pos = ObservationTermCfg(func=isaac_mdp.joint_pos_rel, params={"asset_cfg": mount()})
        critic.rod_joint_vel = ObservationTermCfg(func=isaac_mdp.joint_vel_rel, params={"asset_cfg": mount()})
        self.rewards.heading_drift = RewardTermCfg(
            func=rod_rewards.HeadingDrift,
            weight=self.heading_drift_weight,
            params={"command_name": "base_velocity", "settle_s": 1.0, "half_cost_rad": 0.15},
        )
        max_lin, max_ang, max_joint = self.runaway_limits
        self.terminations.runaway = TerminationTermCfg(
            func=nonfinite_guard.runaway_state,
            time_out=True,
            params={"max_lin_vel": max_lin, "max_ang_vel": max_ang, "max_joint_vel": max_joint, "asset_cfg": legs()},
        )
        # Must stay the last reward term (it checks).
        self.rewards.zero_runaway = RewardTermCfg(
            func=nonfinite_guard.ZeroRunawayRewards, weight=1.0, params={"termination_name": "runaway"}
        )


@configclass
class UnitreeGo2RodWobbleMirrorEnvCfg(UnitreeGo2RodWobbleEnvCfg):
    """RodWobble; its runner adds the left-right mirror loss at coefficient 5."""
