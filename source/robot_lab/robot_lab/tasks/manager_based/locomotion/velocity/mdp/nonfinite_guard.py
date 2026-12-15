"""End a world whose physics has run away, before it turns into NaN and stops the run.

RodWobble 51096 (healthy policy, about 260 M world-steps) stopped on NaN observations. Stress runs with the
51096 actor and training-level action noise (0.97) reproduced it every 22-110 M world-steps, on the hinged plant
and on the rigid-rod plant alike (jobs 51102, 51104, 51105, 51106). The 150-step traces
(results/go2_rod_wobble/bad_world_*.npz) all show the same path: the robot lies upside down (gravity z about +1)
for seconds while its flailing legs spin it (base angular speed 50-85 rad/s); the spin passes 100 rad/s, joint
speeds reach 1e3 rad/s, and the state becomes NaN. The rod hinge stays near zero. Normal motion over 72 M
world-steps peaked at 59 rad/s leg joint speed.

`runaway_state` flags non-finite state or physically impossible root/joint speeds. Use it as a time-out
termination: rsl_rl then bootstraps from the value of the last sane observation, so ending this way neither
rewards nor penalises the policy and gives no reachable state an exit from penalties. `ZeroRunawayRewards`
clears the flagged step's rewards (and those of any world whose step reward is otherwise not finite), so the
blown-up step adds nothing to returns or episode sums. The normal reset restores the world, and Isaac Lab clears
the MuJoCo Warp warm-start and actuator buffers for it.
"""

import torch

from isaaclab.managers import ManagerTermBase, SceneEntityCfg


def runaway_state(env, max_lin_vel, max_ang_vel, max_joint_vel, asset_cfg=SceneEntityCfg("robot")):
    """Worlds whose state is not finite or whose root or joint speed exceeds the given bounds."""
    data = env.scene[asset_cfg.name].data
    root_vel = data.root_com_vel_w.torch
    joint_vel = data.joint_vel.torch
    state = torch.cat((data.root_link_pos_w.torch, data.root_link_quat_w.torch, root_vel,
                       data.joint_pos.torch, joint_vel), dim=-1)
    finite = torch.isfinite(state).all(dim=-1)
    fast = (
        (root_vel[:, :3].norm(dim=-1) > max_lin_vel)
        | (root_vel[:, 3:].norm(dim=-1) > max_ang_vel)
        | (joint_vel[:, asset_cfg.joint_ids].abs().amax(dim=-1) > max_joint_vel)
    )
    return ~finite | fast


class ZeroRunawayRewards(ManagerTermBase):
    """Last reward term: clear every term of the worlds flagged by `termination_name` or with non-finite rewards.

    The reward manager writes each weighted term into its step table and sums the table only after the last term
    has run, so clearing rows here also keeps the total and the episode sums clean. The term itself returns zero.
    Logs Metrics/guard/nonfinite_reward_worlds: reset worlds whose rewards were non-finite while their state was
    not flagged (expected 0; anything else points at a reward term, not the physics).
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.unexplained = torch.zeros(env.num_envs, device=env.device)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self._env.extras.setdefault("log", {})["Metrics/guard/nonfinite_reward_worlds"] = (
            (self.unexplained[ids] > 0).sum().float())
        self.unexplained[ids] = 0

    def __call__(self, env, termination_name):
        manager = env.reward_manager
        own = len(manager.active_terms) - 1
        if not isinstance(manager.get_term_cfg(manager.active_terms[own]).func, ZeroRunawayRewards):
            raise RuntimeError("ZeroRunawayRewards must be the last reward term")
        table = manager._step_reward
        flagged = env.termination_manager.get_term(termination_name)
        nonfinite = ~torch.isfinite(table[:, :own]).all(dim=1)
        self.unexplained += (nonfinite & ~flagged).float()
        table.masked_fill_((flagged | nonfinite).unsqueeze(1), 0.0)
        return torch.zeros(env.num_envs, device=env.device)
