"""Left-right mirror of Go2 observations and actions for the rsl_rl symmetry extension.

The mirror is the reflection through the trunk's x-z plane: lateral velocity, lateral gravity, the lateral and
yaw commands, roll and yaw rates, and heading error change sign; left and right legs swap; hip abduction and the
rod mount's roll hinge change sign. A policy that agrees with its own mirror has no left/right preference, so on
a symmetric robot its straight gait carries no steady yaw rate. Layouts are read from the live managers, so
joint order follows each term's resolved joints.
"""

import math

import torch

from .gyro_consistency import resample_standing_gyro

VECTOR_SIGNS = {
    "base_lin_vel": (1.0, -1.0, 1.0),
    "base_ang_vel": (-1.0, 1.0, -1.0),
    "projected_gravity": (1.0, -1.0, 1.0),
    "velocity_commands": (1.0, -1.0, -1.0),
    "heading_error": (-1.0,),
    "age": (1.0,),
}
JOINT_TERMS = ("joint_pos", "joint_vel", "actions", "rod_joint_pos", "rod_joint_vel")
SIDES = {"FL": "FR", "FR": "FL", "RL": "RR", "RR": "RL"}


def joint_mirror(names):
    """(perm, sign) with mirrored[i] = sign[i] * vector[perm[i]] for a vector over the named joints."""
    index = {name: i for i, name in enumerate(names)}
    perm, sign = [], []
    for name in names:
        side = name[:2]
        partner = SIDES[side] + name[2:] if side in SIDES else name
        perm.append(index[partner])
        sign.append(-1.0 if "_hip_" in name or name == "rod_roll_joint" else 1.0)
    return perm, sign


def _term_joint_names(env, name, cfg):
    if name == "actions":
        return list(env.action_manager.get_term(cfg.params["action_name"])._joint_names)
    robot = env.scene[cfg.params["asset_cfg"].name]
    ids = cfg.params["asset_cfg"].joint_ids
    return list(robot.joint_names) if isinstance(ids, slice) else [robot.joint_names[i] for i in ids]


def mirror_layout(env):
    """Per observation group, and for the actions, the (perm, sign) tensors of the mirror. Cached on env."""
    cached = getattr(env, "_go2_mirror_layout", None)
    if cached is not None:
        return cached
    manager = env.observation_manager
    layout = {}
    for group, names in manager.active_terms.items():
        perm, sign, offset = [], [], 0
        for name, dims, cfg in zip(names, manager.group_obs_term_dim[group], manager._group_obs_term_cfgs[group]):
            width = math.prod(dims)
            if name in VECTOR_SIGNS:
                term_perm, term_sign = list(range(width)), list(VECTOR_SIGNS[name])
            elif name in JOINT_TERMS:
                term_perm, term_sign = joint_mirror(_term_joint_names(env, name, cfg))
            else:
                raise KeyError(f"No mirror rule for observation term {group}/{name}")
            if len(term_sign) != width:
                raise ValueError(f"{group}/{name}: mirror covers {len(term_sign)} of {width} values")
            perm += [offset + i for i in term_perm]
            sign += term_sign
            offset += width
        layout[group] = (torch.tensor(perm, device=env.device), torch.tensor(sign, device=env.device))
    (action_name,) = env.action_manager.active_terms
    action_perm, action_sign = joint_mirror(list(env.action_manager.get_term(action_name)._joint_names))
    layout["__actions__"] = (torch.tensor(action_perm, device=env.device),
                             torch.tensor(action_sign, device=env.device))
    env._go2_mirror_layout = layout
    return layout


def mirror(env, obs=None, actions=None):
    """rsl_rl augmentation: [original, mirrored] for observations and/or actions."""
    layout = mirror_layout(env.unwrapped)
    obs_out = actions_out = None
    if obs is not None:
        other = obs.clone()
        for group in obs.keys():
            perm, sign = layout[group]
            other[group] = obs[group][:, perm] * sign
        obs_out = torch.cat((obs, other), dim=0)
    if actions is not None:
        perm, sign = layout["__actions__"]
        actions_out = torch.cat((actions, actions[:, perm] * sign), dim=0)
    return obs_out, actions_out


def resample_gyro_and_mirror(env, obs=None, actions=None):
    """[original, standing-gyro resample (gyro_consistency), mirrored], so one mirror loss covers both."""
    obs_out = actions_out = None
    if obs is not None:
        doubled, _ = resample_standing_gyro(env, obs=obs)
        mirrored, _ = mirror(env, obs=obs)
        obs_out = torch.cat((doubled, mirrored[obs.batch_size[0]:]), dim=0)
    if actions is not None:
        _, doubled = resample_standing_gyro(env, actions=actions)
        _, mirrored = mirror(env, actions=actions)
        actions_out = torch.cat((doubled, mirrored[actions.shape[0]:]), dim=0)
    return obs_out, actions_out


# Deployed actor layout (45 inputs, 12 outputs): gyro, gravity, command, then joint position, joint velocity and
# last action over the legs in this order. RC4 / rl_sar use the same order.
POLICY_JOINTS = tuple(f"{leg}_{part}_joint" for leg in ("FR", "FL", "RR", "RL") for part in ("hip", "thigh", "calf"))
POLICY_TERMS = ("base_ang_vel", "projected_gravity", "velocity_commands", "joint_pos", "joint_vel", "actions")


def actor_mirror(joint_names=POLICY_JOINTS, terms=POLICY_TERMS):
    """(obs perm, obs sign, action perm, action sign) for the deployed 45-input actor."""
    perm, sign = [], []
    joint_perm, joint_sign = joint_mirror(list(joint_names))
    for term in terms:
        offset = len(perm)
        if term in JOINT_TERMS:
            perm.extend(offset + i for i in joint_perm)
            sign.extend(joint_sign)
        else:
            perm.extend(range(offset, offset + len(VECTOR_SIGNS[term])))
            sign.extend(VECTOR_SIGNS[term])
    return perm, sign, joint_perm, joint_sign


class SymmetricActor(torch.nn.Module):
    """a(o) = (pi(o) + M_a pi(M_o o)) / 2: an exactly left-right symmetric policy built from any actor.

    On a symmetric robot such a policy walks a straight command without a steady turn. 51096 at 17600 iterations
    turned -9 to -14 deg per 10 s in the training simulator; averaged with its mirror it turned -1 to +1 deg.
    """

    def __init__(self, actor, joint_names=POLICY_JOINTS, terms=POLICY_TERMS):
        super().__init__()
        self.actor = actor
        obs_perm, obs_sign, act_perm, act_sign = actor_mirror(joint_names, terms)
        self.register_buffer("obs_perm", torch.tensor(obs_perm, dtype=torch.long))
        self.register_buffer("obs_sign", torch.tensor(obs_sign))
        self.register_buffer("act_perm", torch.tensor(act_perm, dtype=torch.long))
        self.register_buffer("act_sign", torch.tensor(act_sign))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        n = obs.shape[0]
        both = self.actor(torch.cat((obs, obs[:, self.obs_perm] * self.obs_sign), dim=0))
        return 0.5 * (both[:n] + both[n:][:, self.act_perm] * self.act_sign)
