"""Replay an exported Go2 policy in native MuJoCo with the training URDF and deployment PD."""
import argparse
import csv
import hashlib
import json
import multiprocessing as mp
import xml.etree.ElementTree as ET
from functools import partial
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
import yaml

from robot_lab.assets import ROBOT_LAB_ASSETS_DIR
from robot_lab.assets.go2_rod import ROD_MOUNT_ARMATURE, ROD_MOUNT_JOINTS, rod_dimensions, rod_urdf

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT / "references/robot_lab_go2_r53_s_kp30_kd1p5_s44"
URDF = ROBOT_LAB_ASSETS_DIR / "Robots/unitree/go2_description/urdf/go2_description.urdf"
PROFILES = np.array([(0, 0, 0), (.8, 0, 0), (-.5, 0, 0), (0, .5, 0), (0, 0, .8), (.6, 0, .7)])
NAMES = ("stand", "forward", "reverse", "lateral", "yaw", "turn")
PHYSICS_DT = .005
SUBSTEPS = 4


def build_model(dims, wobble=None):
    """Go2 with the rod welded, or hinged at the mount when wobble=(stiffness N*m/rad, damping N*m*s/rad)."""
    length, mass, x, y = dims
    urdf = ET.parse(rod_urdf(URDF, *dims, compliant=wobble is not None)).getroot()
    for link in urdf.findall("link"):
        for visual in link.findall("visual"):
            link.remove(visual)
    ET.SubElement(ET.SubElement(urdf, "mujoco"), "compiler", fusestatic="false")
    ET.SubElement(urdf, "link", name="world")
    joint = ET.SubElement(urdf, "joint", name="root", type="floating")
    ET.SubElement(joint, "parent", link="world")
    ET.SubElement(joint, "child", link="base")
    xml = ET.fromstring(mj.MjSpec.from_string(ET.tostring(urdf, encoding="unicode")).to_xml())
    xml.find("compiler").set("inertiafromgeom", "false")
    ET.SubElement(xml, "option", timestep=str(PHYSICS_DT), integrator="implicitfast", gravity="0 0 -9.81")
    world = xml.find("worldbody")
    # Complementary collision masks preserve ground contacts and disable self contact.
    for geom in world.iter("geom"):
        geom.set("contype", "2")
        geom.set("conaffinity", "1")
    ET.SubElement(world, "geom", name="floor", type="plane", size="0 0 .1",
                  contype="1", conaffinity="2", friction="1 .005 .0001", rgba=".8 .82 .84 1")
    ET.SubElement(world, "light", pos="2 -3 6", dir="-.2 .5 -1", directional="true")
    base = world.find("body[@name='base']")
    base.set("pos", "0 0 .32")
    ET.SubElement(base, "site", name="base_origin", size=".002")
    rod = base.find(".//body[@name='back_rod']")
    rod.find("geom").set("rgba", ".92 .32 .06 1")
    ET.SubElement(rod, "site", name="tip", pos=f"{x} {y} {length}", size=".012", rgba=".8 .15 .02 1")
    for j in base.iter("joint"):
        if j.get("type") != "free":
            j.set("armature", ".02" if "_calf_" in j.get("name") else ".01")
    if wobble is not None:
        # Same spring, damper and armature as the training actuator (UnitreeGo2RodWobbleEnvCfg).
        for name in ROD_MOUNT_JOINTS:
            j = base.find(f".//joint[@name='{name}']")
            j.set("stiffness", str(wobble[0]))
            j.set("damping", str(wobble[1]))
            j.set("armature", str(ROD_MOUNT_ARMATURE))
    source = ET.tostring(xml, encoding="unicode")
    model = mj.MjModel.from_xml_string(source)
    np.testing.assert_allclose(model.body("back_rod").mass, mass, atol=5e-7)
    expected_mass = sum(float(node.get("value")) for node in urdf.findall("link/inertial/mass"))
    np.testing.assert_allclose(model.body_mass.sum(), expected_mass, atol=2e-5)
    assert (model.nq, model.nv) == ((19, 18) if wobble is None else (21, 20))
    return model, source


class Replay:
    def __init__(self, model, config, joints):
        self.m = model
        self.d = mj.MjData(model)
        self.q = np.array([model.joint(name).qposadr.item() for name in joints])
        self.v = np.array([model.joint(name).dofadr.item() for name in joints])
        self.home = np.array(config["default_dof_pos"])
        self.kp, self.kd = np.array(config["rl_kp"]), np.array(config["rl_kd"])
        self.limit = np.array(config["torque_limits"])
        self.scale = np.array(config["action_scale"])
        self.lower, self.upper = np.array(config["clip_actions_lower"]), np.array(config["clip_actions_upper"])
        self.obs_clip = config["clip_obs"]
        self.obs_scale = np.r_[[config["ang_vel_scale"]]*3, np.ones(3), config["commands_scale"],
                               [config["dof_pos_scale"]]*12, [config["dof_vel_scale"]]*12, np.ones(12)]
        self.base = model.body("base").id
        self.tip = model.site("tip").id
        self.base_site = model.site("base_origin").id
        self.motion = np.empty(6)
        self.sigmas = np.repeat([.2, .05, 0., .01, 1.5, 0.], [3, 3, 3, 12, 12, 12])

    def reset(self):
        mj.mj_resetData(self.m, self.d)
        self.d.qpos[self.q] = self.home
        mj.mj_forward(self.m, self.d)

    def heading(self):
        rot = self.d.xmat[self.base].reshape(3, 3)
        forward = rot[:2, 0]
        c, s = forward / np.linalg.norm(forward)
        return np.array([[c, -s], [s, c]])

    def push(self, sign, strong):
        rot = self.d.xmat[self.base].reshape(3, 3)
        heading = self.heading()
        delta_v = np.r_[heading[:, 1] * sign * (.6 + .4*strong), 0.]
        delta_w = np.r_[heading[:, 0] * -sign * (1. + strong), 0.]
        # MuJoCo free-joint translation is at the link origin, the kick specifies COM velocity.
        self.d.qvel[:3] += delta_v - np.cross(delta_w, self.d.xipos[self.base] - self.d.xpos[self.base])
        self.d.qvel[3:6] += rot.T @ delta_w
        mj.mj_forward(self.m, self.d)

    def measure(self, cmd):
        d = self.d
        heading = self.heading()
        mj.mj_objectVelocity(self.m, d, mj.mjtObj.mjOBJ_SITE, self.tip, self.motion, 0)
        offset = d.site_xpos[self.tip, :2] - d.site_xpos[self.base_site, :2]
        turn_xy = np.array([-offset[1], offset[0]]) * cmd[2]
        tip_err = heading.T @ (self.motion[3:5] - turn_xy) - cmd[:2]
        mj.mj_objectVelocity(self.m, d, mj.mjtObj.mjOBJ_SITE, self.base_site, self.motion, 0)
        tilt = np.degrees(np.arccos(np.clip(d.xmat[self.base, 8], -1., 1.)))
        return (*tip_err, *(heading.T @ self.motion[3:5]), self.motion[2], tilt, d.xpos[self.base, 2])

    def policy_target(self, actor, cmd, previous, noise):
        d = self.d
        gravity = -d.xmat[self.base].reshape(3, 3)[2]
        obs = np.concatenate((d.qvel[3:6], gravity, cmd, d.qpos[self.q]-self.home, d.qvel[self.v], previous))
        obs = np.clip(obs + noise, -self.obs_clip, self.obs_clip) * self.obs_scale
        action = actor(torch.from_numpy(obs.astype(np.float32))[None])[0].numpy()
        previous = np.clip(action, self.lower, self.upper)
        return previous, self.home + self.scale * previous

    def physics_step(self, target):
        d = self.d
        tau = self.kp*(target-d.qpos[self.q]) - self.kd*d.qvel[self.v]
        d.qfrc_applied[self.v] = np.clip(tau, -self.limit, self.limit)
        mj.mj_step(self.m, d)

    @torch.inference_mode()
    def trial(self, actor, profile, sign, strong, seed, noisy, save_positions):
        self.reset()
        d = self.d
        rng = np.random.default_rng(seed)
        noise = rng.uniform(-1., 1., (500, 45)) * self.sigmas if noisy else np.zeros((500, 45))
        if noisy:
            noise[:, 9:21] += rng.uniform(-.015, .015, 12)  # fixed encoder offset
        previous = np.zeros(12)
        trace = np.empty((500, 7))
        positions = []
        for k in range(500):
            cmd = PROFILES[profile] if 50 <= k < 400 else PROFILES[0]
            if k == 250:
                self.push(sign, strong)
            previous, target = self.policy_target(actor, cmd, previous, noise[k])
            for _ in range(SUBSTEPS):
                self.physics_step(target)
            mj.mj_forward(self.m, d)  # synchronize sites and velocities to the same post-step state
            trace[k] = self.measure(cmd)
            if save_positions:
                positions.append(d.qpos.copy())
        if not np.isfinite(trace).all() or abs(d.time - 10) > 1e-6:
            raise RuntimeError("Invalid MuJoCo trajectory")
        return trace, positions


def measure_trial(a, profile):
    tip2 = (a[:, :2]**2).sum(1)
    unstable = (a[:, 5] > 60) | (a[:, 6] < .16)
    healthy = ~np.logical_or.accumulate(unstable)
    ok = (tip2[250:400] < .5**2) & (a[250:400, 5] < 12) & healthy[250:400]
    return dict(steady_tip_mse=tip2[150:250].mean(), stop_mse=tip2[450:].mean(), brake_mse=tip2[400:410].mean(),
                actual_vx=a[150:250, 2].mean(), actual_vy=a[150:250, 3].mean(), actual_yaw=a[150:250, 4].mean(),
                yaw_mse=((a[150:250, 4]-PROFILES[profile, 2])**2).mean(),
                recovered=int(np.lib.stride_tricks.sliding_window_view(ok, 10).all(1).any()),
                unstable=int(unstable.any()), fell=int((a[:, 5] > 60).any()), peak_tilt=a[250:400, 5].max())


def evaluate_rod(item, policy, output, noisy_repeats):
    index, dims = item
    torch.set_num_threads(1)
    actor = torch.jit.load(str(policy), map_location="cpu").eval()
    cfg = next(iter(yaml.safe_load((REFERENCE / "config.yaml").read_text()).values()))
    joints = json.loads((REFERENCE / "export_receipt.json").read_text())["joint_names"]
    model, scene = build_model(dims)
    sim = Replay(model, cfg, joints)
    sim.reset()
    np.testing.assert_allclose(sim.d.site_xpos[sim.tip] - sim.d.site_xpos[sim.base_site],
                               [dims[2], dims[3], .057+dims[0]], atol=1e-6)
    if index == 0:
        (output / "nominal.xml").write_text(scene)
    rows = []
    for rep in range(noisy_repeats + 1):
        for profile, name in enumerate(NAMES):
            for sign in (-1, 1):
                for strong in (0, 1):
                    seed = np.random.SeedSequence([77123, index, rep, profile, sign+1, strong])
                    save = index == 0 and rep == 1 and sign == 1 and strong and name in ("forward", "lateral")
                    a, pos = sim.trial(actor, profile, sign, strong, seed, rep > 0, save)
                    if save:
                        np.savez_compressed(output / f"{name}.npz", qpos=pos, trace=a)
                    rows.append(dict(rod=index, length=dims[0], mass=dims[1], mount_x=dims[2], mount_y=dims[3],
                                     noisy=int(rep > 0), repeat=rep, profile=name, push_sign=sign, strong=strong,
                                     **measure_trial(a, profile)))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--rod-seed", type=int, default=1913)
    parser.add_argument("--rod-count", type=int, choices=range(1, 18), default=17)
    parser.add_argument("--noisy-repeats", type=int, default=2)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    work = partial(evaluate_rod, policy=args.policy, output=args.output, noisy_repeats=args.noisy_repeats)
    items = list(enumerate(rod_dimensions(args.rod_seed)[:args.rod_count]))
    with mp.get_context("fork").Pool(args.workers) as pool, (args.output / "trials.csv").open("w") as f:
        writer = None
        for rows in pool.imap_unordered(work, items):
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
            writer.writerows(rows)
            f.flush()
            print(f"Rod {rows[0]['rod']} completed ({len(rows)} trials)", flush=True)
    (args.output / "run.json").write_text(json.dumps(dict(mujoco=mj.__version__, policy=str(args.policy.resolve()),
        sha256=hashlib.sha256(args.policy.read_bytes()).hexdigest(), physics_dt=PHYSICS_DT, substeps=SUBSTEPS,
        rod_seed=args.rod_seed, rod_count=args.rod_count, noisy_repeats=args.noisy_repeats), indent=2))
