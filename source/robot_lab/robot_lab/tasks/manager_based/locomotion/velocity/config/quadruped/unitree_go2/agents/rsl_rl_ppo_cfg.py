# Copyright (c) 2024-2026 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


@configclass
class UnitreeGo2RoughPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 20000
    save_interval = 100
    experiment_name = "unitree_go2_rough"
    actor = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=False,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0),
    )
    critic = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=False,
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class UnitreeGo2FlatPPORunnerCfg(UnitreeGo2RoughPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()

        self.max_iterations = 5000
        self.experiment_name = "unitree_go2_flat"


@configclass
class UnitreeGo2FlatNormalizedPPORunnerCfg(UnitreeGo2FlatPPORunnerCfg):
    """R5 keeps the original PPO recipe and normalizes both observation groups."""

    def __post_init__(self):
        super().__post_init__()
        self.actor.obs_normalization = True
        self.critic.obs_normalization = True


@configclass
class UnitreeGo2X5PosePPORunnerCfg(UnitreeGo2FlatNormalizedPPORunnerCfg):
    """vel-pose-track v3: L1 PPO unchanged; longer budget (compare at 5000 and 8000)."""

    def __post_init__(self):
        super().__post_init__()
        self.max_iterations = 8000
        self.experiment_name = "unitree_go2_x5_pose"


@configclass
class UnitreeGo2LocoR19PPORunnerCfg(UnitreeGo2FlatNormalizedPPORunnerCfg):
    """loco-r19: normalized PPO at the formal loco budget of 2500 updates (D-043)."""

    def __post_init__(self):
        super().__post_init__()
        self.max_iterations = 2500


@configclass
class UnitreeGo2RodPPORunnerCfg(UnitreeGo2FlatNormalizedPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.clip_actions = 10.0
        self.max_iterations = 8000
        self.seed = 44
        self.experiment_name = "unitree_go2_rod"


@configclass
class UnitreeGo2NoRodPPORunnerCfg(UnitreeGo2RodPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "unitree_go2_no_rod"


@configclass
class UnitreeGo2RodTrackingPPORunnerCfg(UnitreeGo2RodPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "unitree_go2_rod_tracking"


@configclass
class UnitreeGo2RodPredictivePPORunnerCfg(UnitreeGo2RodPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "unitree_go2_rod_predictive"


@configclass
class UnitreeGo2RodStridePPORunnerCfg(UnitreeGo2RodPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "unitree_go2_rod_stride"


@configclass
class UnitreeGo2RodContinuePPORunnerCfg(UnitreeGo2RodStridePPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "unitree_go2_rod_continue"
        self.max_iterations = 400
        self.seed = 45


@configclass
class UnitreeGo2RodQuietPPORunnerCfg(UnitreeGo2RodContinuePPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        from isaaclab_rl.rsl_rl.symmetry_cfg import RslRlSymmetryCfg
        from .gyro_consistency import resample_standing_gyro

        self.experiment_name = "unitree_go2_rod_quiet"
        self.obs_groups = {"actor": ["policy"], "critic": ["critic"]}
        self.algorithm.symmetry_cfg = RslRlSymmetryCfg(
            data_augmentation_func=resample_standing_gyro,
            use_mirror_loss=True,
            mirror_loss_coeff=10.0,
        )


@configclass
class UnitreeGo2RodYawPPORunnerCfg(UnitreeGo2RodContinuePPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "unitree_go2_rod_yaw"


@configclass
class UnitreeGo2RodLiftPPORunnerCfg(UnitreeGo2RodQuietPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "unitree_go2_rod_lift"
        self.algorithm.symmetry_cfg.mirror_loss_coeff = 40.0
        self.max_iterations = 600
        self.seed = 46


@configclass
class UnitreeGo2RodPacedPPORunnerCfg(UnitreeGo2RodLiftPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "unitree_go2_rod_paced"
        self.max_iterations = 1000
        self.seed = 48


@configclass
class UnitreeGo2RodSlowPPORunnerCfg(UnitreeGo2RodPacedPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "unitree_go2_rod_slow"
        self.max_iterations = 550
        self.seed = 49


@configclass
class UnitreeGo2RodUprightPPORunnerCfg(UnitreeGo2RodSlowPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "unitree_go2_rod_upright"
        self.max_iterations = 700
        self.seed = 50


@configclass
class UnitreeGo2RodTrot3PPORunnerCfg(UnitreeGo2RodPacedPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "unitree_go2_rod_trot3"
        self.max_iterations = 1200
        self.seed = 51


@configclass
class UnitreeGo2RodStraightPPORunnerCfg(UnitreeGo2RodUprightPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "unitree_go2_rod_straight"
        self.max_iterations = 600
        self.seed = 52


@configclass
class UnitreeGo2RodKneePPORunnerCfg(UnitreeGo2RodStraightPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "unitree_go2_rod_knee"
        self.max_iterations = 700
        self.seed = 53


@configclass
class UnitreeGo2RodKneeFirmPPORunnerCfg(UnitreeGo2RodKneePPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "unitree_go2_rod_knee_firm"
        self.seed = 54


@configclass
class UnitreeGo2RodShankPPORunnerCfg(UnitreeGo2RodKneeFirmPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "unitree_go2_rod_shank"
        self.seed = 55


@configclass
class UnitreeGo2RodShankFirmPPORunnerCfg(UnitreeGo2RodShankPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "unitree_go2_rod_shank_firm"
        self.seed = 56


@configclass
class UnitreeGo2RodDelayPPORunnerCfg(UnitreeGo2RodShankFirmPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "unitree_go2_rod_delay"
        self.seed = 57
        # New plant (delay, no rod) and new stop behaviour: longer than the 700-iteration posture stages.
        self.max_iterations = 1500


@configclass
class UnitreeGo2RodDelayWidePPORunnerCfg(UnitreeGo2RodDelayPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "unitree_go2_rod_delay_wide"
        self.seed = 58


@configclass
class UnitreeGo2RodReachPPORunnerCfg(UnitreeGo2RodDelayWidePPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "unitree_go2_rod_reach"
        self.seed = 59


@configclass
class UnitreeGo2RodReachTrackPPORunnerCfg(UnitreeGo2RodReachPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "unitree_go2_rod_reach_track"
        self.seed = 60


@configclass
class UnitreeGo2RodReachTrack3PPORunnerCfg(UnitreeGo2RodReachPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "unitree_go2_rod_reach_track3"
        self.seed = 61


@configclass
class UnitreeGo2RodReachTrackRodOnlyPPORunnerCfg(UnitreeGo2RodReachPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "unitree_go2_rod_reach_track_rod_only"
        self.seed = 62


@configclass
class UnitreeGo2RodWobblePPORunnerCfg(UnitreeGo2RodReachTrackPPORunnerCfg):
    """RodReachTrack runner (standing-gyro consistency loss at 40) for the RodWobble plant."""

    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "unitree_go2_rod_wobble"
        self.max_iterations = 3000
        self.seed = 63


@configclass
class UnitreeGo2RodWobbleMirrorPPORunnerCfg(UnitreeGo2RodWobblePPORunnerCfg):
    """RodWobble with one loss over the standing-gyro resample and the left-right mirror, at coefficient 5.

    A mirror-consistent actor has no left/right preference to turn with. 51040 starts far from it (mirror-slice
    MSE about 2.1 in action units); at coefficient 40 (51095) the loss forced symmetry within 25 updates while
    leg-ground contact rose from 0.2% to 21% and the reward fell from 69 to 14.
    """

    def __post_init__(self):
        super().__post_init__()
        from .go2_symmetry import resample_gyro_and_mirror

        self.experiment_name = "unitree_go2_rod_wobble_mirror"
        self.algorithm.symmetry_cfg.data_augmentation_func = resample_gyro_and_mirror
        self.algorithm.symmetry_cfg.mirror_loss_coeff = 5.0
        self.seed = 64
