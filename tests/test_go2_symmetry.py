"""Left-right mirror of the Go2 observations and actions, and the hinged rod model."""

import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

import torch
from tensordict import TensorDict

from robot_lab.tasks.manager_based.locomotion.velocity.config.quadruped.unitree_go2.agents import go2_symmetry
from robot_lab.tasks.manager_based.locomotion.velocity.config.quadruped.unitree_go2.agents.go2_symmetry import (
    joint_mirror,
    mirror,
    resample_gyro_and_mirror,
)

LEGS = [f"{leg}_{part}_joint" for leg in ("FR", "FL", "RR", "RL") for part in ("hip", "thigh", "calf")]
# Newton's articulation order differs from the policy's; the mirror must follow each term's own order.
NATIVE = [f"{leg}_{part}_joint" for part in ("hip", "thigh", "calf") for leg in ("FL", "FR", "RL", "RR")]
ROBOT = NATIVE[:6] + ["rod_roll_joint", "rod_pitch_joint"] + NATIVE[6:]


def test_joint_mirror_swaps_sides_and_flips_hip_and_rod_roll():
    perm, sign = joint_mirror(LEGS)
    v = torch.arange(1.0, 13.0)
    mirrored = v[perm] * torch.tensor(sign)
    # FR (hip, thigh, calf) takes FL's values with the hip negated, and so on.
    assert mirrored.tolist() == [-4, 5, 6, -1, 2, 3, -10, 11, 12, -7, 8, 9]
    perm, sign = joint_mirror(["rod_roll_joint", "rod_pitch_joint"])
    assert perm == [0, 1] and sign == [-1.0, 1.0]


def _env():
    robot = SimpleNamespace(joint_names=ROBOT)
    legs_native = SimpleNamespace(name="robot", joint_ids=[i for i, n in enumerate(ROBOT) if not n.startswith("rod")])
    legs_policy = SimpleNamespace(name="robot", joint_ids=[ROBOT.index(n) for n in LEGS])
    rod = SimpleNamespace(name="robot", joint_ids=[ROBOT.index("rod_roll_joint"), ROBOT.index("rod_pitch_joint")])
    term = lambda asset: SimpleNamespace(params={"asset_cfg": asset})
    last = SimpleNamespace(params={"action_name": "joint_pos"})
    plain = SimpleNamespace(params={})
    groups = {
        "policy": [("base_ang_vel", 3, plain), ("projected_gravity", 3, plain), ("velocity_commands", 3, plain),
                   ("joint_pos", 12, term(legs_policy)), ("joint_vel", 12, term(legs_policy)), ("actions", 12, last)],
        "critic": [("base_lin_vel", 3, plain), ("base_ang_vel", 3, plain), ("projected_gravity", 3, plain),
                   ("velocity_commands", 3, plain), ("joint_pos", 12, term(legs_native)),
                   ("joint_vel", 12, term(legs_native)), ("actions", 12, last), ("heading_error", 1, plain),
                   ("rod_joint_pos", 2, term(rod)), ("rod_joint_vel", 2, term(rod))],
        "command_timing": [("age", 1, plain)],
    }
    manager = SimpleNamespace(
        active_terms={g: [t[0] for t in terms] for g, terms in groups.items()},
        group_obs_term_dim={g: [(t[1],) for t in terms] for g, terms in groups.items()},
        _group_obs_term_cfgs={g: [t[2] for t in terms] for g, terms in groups.items()},
    )
    actions = SimpleNamespace(active_terms=["joint_pos"],
                              get_term=lambda _: SimpleNamespace(_joint_names=LEGS))
    env = SimpleNamespace(observation_manager=manager, action_manager=actions, scene={"robot": robot}, device="cpu")
    env.unwrapped = env
    return env


def test_mirror_layout_flips_lateral_quantities_and_is_an_involution():
    env = _env()
    torch.manual_seed(0)
    n = 5
    obs = TensorDict({"policy": torch.randn(n, 45), "critic": torch.randn(n, 53),
                      "command_timing": torch.rand(n, 1)}, batch_size=[n])
    obs["critic"][:, 8] = -1.0  # upright gravity, for the gyro resample below
    doubled, _ = mirror(env, obs=obs)
    assert doubled.batch_size[0] == 2 * n
    m = doubled[n:]
    p, q = obs["policy"], m["policy"]
    torch.testing.assert_close(q[:, :3], p[:, :3] * torch.tensor([-1.0, 1.0, -1.0]))  # roll and yaw rates
    torch.testing.assert_close(q[:, 4], -p[:, 4])  # lateral gravity
    torch.testing.assert_close(q[:, 6:9], p[:, 6:9] * torch.tensor([1.0, -1.0, -1.0]))  # vx, vy, wz commands
    torch.testing.assert_close(q[:, 9], -p[:, 12])  # FR hip <- -FL hip (policy order)
    torch.testing.assert_close(q[:, 33 + 1], p[:, 33 + 4])  # FR thigh action <- FL thigh action
    c, d = obs["critic"], m["critic"]
    torch.testing.assert_close(d[:, 1], -c[:, 1])  # lateral velocity
    torch.testing.assert_close(d[:, 12], -c[:, 13])  # native order: FL hip <- -FR hip
    torch.testing.assert_close(d[:, 48:], c[:, 48:] * torch.tensor([-1.0, -1.0, 1.0, -1.0, 1.0]))
    torch.testing.assert_close(m["command_timing"], obs["command_timing"])
    twice, _ = mirror(env, obs=m)
    for group in obs.keys():
        torch.testing.assert_close(twice[n:][group], obs[group])
    actions = torch.randn(n, 12)
    _, a = mirror(env, actions=actions)
    torch.testing.assert_close(a[n:][:, 0], -actions[:, 3])
    _, a3 = resample_gyro_and_mirror(env, actions=actions)
    torch.testing.assert_close(a3, torch.cat((actions, actions, a[n:])))
    o3, _ = resample_gyro_and_mirror(env, obs=obs)
    assert o3.batch_size[0] == 3 * n
    torch.testing.assert_close(o3[2 * n:]["critic"], d)


def test_missing_mirror_rule_is_an_error():
    env = _env()
    env.observation_manager.active_terms["policy"][0] = "height_scan"
    try:
        go2_symmetry.mirror_layout(env)
    except KeyError as error:
        assert "height_scan" in str(error)
    else:
        raise AssertionError("expected KeyError")


def test_compliant_rod_urdf_hinges_the_rod_at_the_welded_mount_frame():
    from robot_lab.assets import ROBOT_LAB_ASSETS_DIR
    from robot_lab.assets.go2_rod import ROD_MOUNT_JOINTS, rod_urdf

    source = ROBOT_LAB_ASSETS_DIR / "Robots/unitree/go2_description/urdf/go2_description.urdf"
    welded = ET.parse(rod_urdf(Path(source), 1.5, 0.48, 0.02, -0.01)).getroot()
    hinged = ET.parse(rod_urdf(Path(source), 1.5, 0.48, 0.02, -0.01, compliant=True)).getroot()
    joints = {j.get("name"): j for j in hinged.findall("joint")}
    assert "back_rod_mount" in {j.get("name") for j in welded.findall("joint")} and "back_rod_mount" not in joints
    roll, pitch = (joints[name] for name in ROD_MOUNT_JOINTS)
    assert (roll.find("parent").get("link"), roll.find("child").get("link")) == ("base", "rod_gimbal")
    assert (pitch.find("parent").get("link"), pitch.find("child").get("link")) == ("rod_gimbal", "back_rod")
    assert roll.find("axis").get("xyz") == "1 0 0" and pitch.find("axis").get("xyz") == "0 1 0"
    assert roll.find("origin").get("xyz") == "0 0 0.057"
    # The rod link itself (inertia about its base, geometry) is identical in both models.
    welded_rod = welded.find("link[@name='back_rod']")
    hinged_rod = hinged.find("link[@name='back_rod']")
    assert ET.tostring(welded_rod) == ET.tostring(hinged_rod)


def test_widened_critic_checkpoint_keeps_values_and_appends_inputs():
    import importlib.util

    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("widen", root / "scripts/tools/widen_critic_checkpoint.py")
    widen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(widen)
    torch.manual_seed(1)
    layer, head = torch.nn.Linear(48, 8), torch.nn.Linear(8, 1)
    mean, std = torch.randn(1, 48), torch.rand(1, 48) + 0.5
    actor_layer = torch.nn.Parameter(torch.randn(8, 45))
    optimizer = torch.optim.Adam([actor_layer, layer.weight, layer.bias])
    (actor_layer.sum() + layer.weight.square().sum() + layer.bias.sum()).backward()
    optimizer.step()
    checkpoint = {
        "critic_state_dict": {"mlp.0.weight": layer.weight.detach().clone(), "obs_normalizer._mean": mean.clone(),
                              "obs_normalizer._var": std.square(), "obs_normalizer._std": std.clone()},
        "optimizer_state_dict": optimizer.state_dict(),
        "iter": 7,
    }
    assert widen.widen(checkpoint, widen.WOBBLE_STDS) == (48, 53)
    critic = checkpoint["critic_state_dict"]
    x = torch.randn(4, 53)

    def value(weight, mu, sigma, inputs):
        return head(torch.nn.functional.linear((inputs - mu) / sigma, weight, layer.bias))

    torch.testing.assert_close(value(critic["mlp.0.weight"], critic["obs_normalizer._mean"],
                                     critic["obs_normalizer._std"], x), value(layer.weight, mean, std, x[:, :48]))
    torch.testing.assert_close(critic["obs_normalizer._std"][0, 48:], torch.tensor(widen.WOBBLE_STDS))
    state = checkpoint["optimizer_state_dict"]["state"]
    assert state[0]["exp_avg"].shape == (8, 45) and state[1]["exp_avg"].shape == (8, 53)
    assert not state[1]["exp_avg_sq"][:, 48:].any()


def test_exported_symmetric_actor_uses_the_training_mirror_and_is_exactly_symmetric():
    from robot_lab.tasks.manager_based.locomotion.velocity.config.quadruped.unitree_go2.agents.go2_symmetry import (
        SymmetricActor,
        mirror_layout,
    )

    env = _env()
    layout = mirror_layout(env)
    torch.manual_seed(3)
    actor = torch.nn.Sequential(torch.nn.Linear(45, 32), torch.nn.ELU(), torch.nn.Linear(32, 12))
    sym = SymmetricActor(actor)
    assert sym.obs_perm.tolist() == layout["policy"][0].tolist()
    assert sym.obs_sign.tolist() == layout["policy"][1].tolist()
    assert sym.act_perm.tolist() == layout["__actions__"][0].tolist()
    assert sym.act_sign.tolist() == layout["__actions__"][1].tolist()
    obs = torch.randn(64, 45)
    mirrored_obs = obs[:, sym.obs_perm] * sym.obs_sign
    torch.testing.assert_close(sym(mirrored_obs), sym(obs)[:, sym.act_perm] * sym.act_sign)
    straight = torch.zeros(1, 45)
    straight[0, 5] = -1.0  # upright, standing still, zero command: the mirror maps it to itself
    torch.testing.assert_close(mirrored_obs[:0], obs[:0])
    out = sym(straight)
    torch.testing.assert_close(out, out[:, sym.act_perm] * sym.act_sign)
    torch.jit.script(sym)
