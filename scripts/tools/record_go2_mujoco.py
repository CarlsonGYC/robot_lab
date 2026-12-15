"""Record command sweeps and paired force-pulse replays of an exported Go2 policy."""
import argparse
import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
import yaml

from eval_go2_mujoco import PHYSICS_DT, REFERENCE, ROOT, SUBSTEPS, Replay, build_model

DT = PHYSICS_DT * SUBSTEPS
STOP = (0., 0., 0.)
FORWARD = [(v, 0., 0.) for v in (.2, .4, .6, .8, 1., -.3, -.5)]
MANEUVERS = [(0., y, 0.) for y in (.25, .5, -.25, -.5)] + [
    (0., 0., .8), (0., 0., -.8), (.6, 0., .7), (.6, 0., -.7)]


@dataclass(frozen=True)
class Pulse:
    name: str
    cmd: tuple
    location: str
    xy: tuple
    start: float = 3.
    duration: float = .3


PULSES = [
    Pulse('slow_forward', (.2, 0., 0.), 'base', (0., 35.)),
    Pulse('cruise', (.8, 0., 0.), 'base', (0., -50.)),
    Pulse('fast_forward', (1., 0., 0.), 'base', (-60., 0.)),
    Pulse('reverse', (-.5, 0., 0.), 'base', (40., 0.)),
    Pulse('lateral', (0., .5, 0.), 'base', (0., -50.)),
    Pulse('turn_tip', (.6, 0., .7), 'tip', (0., 10.)),
]


def speed_plan(commands, hold_s=4.):
    return [(1., STOP), *((hold_s, cmd) for cmd in commands), (2., STOP)]


@torch.inference_mode()
def rollout(sim, actor, plan, seed, pulse=None):
    command = np.concatenate([np.tile(cmd, (round(duration / DT), 1)) for duration, cmd in plan])
    n = len(command)
    sim.reset()
    rng = np.random.default_rng(seed)
    noise = rng.uniform(-1., 1., (n, 45)) * sim.sigmas
    noise[:, 9:21] += rng.uniform(-.015, .015, 12)
    qpos = np.empty((n, sim.m.nq))
    trace = np.empty((n, 7))
    tip_xy = np.empty((n, 2))
    force_w = np.zeros((n, 3))
    previous = np.zeros(12)
    if pulse:
        first = round(pulse.start / DT)
        last = first + round(pulse.duration / DT)
        body = sim.base if pulse.location == 'base' else sim.m.body('back_rod').id
    for k, cmd in enumerate(command):
        previous, target = sim.policy_target(actor, cmd, previous, noise[k])
        if pulse and k == first:
            # The direction is fixed in world axes at onset, even as the body turns.
            force_w[first:last, :2] = sim.heading() @ pulse.xy
        for _ in range(SUBSTEPS):
            if pulse:
                if pulse.location == 'tip' and first <= k < last:
                    # Synchronize the application point with the current physics substep.
                    mj.mj_kinematics(sim.m, sim.d)
                    offset = sim.d.site_xpos[sim.tip] - sim.d.xipos[body]
                    sim.d.xfrc_applied[body, 3:] = np.cross(offset, force_w[k])
                else:
                    sim.d.xfrc_applied[body, 3:] = 0.
                sim.d.xfrc_applied[body, :3] = force_w[k]
            sim.physics_step(target)
        mj.mj_forward(sim.m, sim.d)
        trace[k] = sim.measure(cmd)
        mj.mj_objectVelocity(sim.m, sim.d, mj.mjtObj.mjOBJ_SITE, sim.tip, sim.motion, 0)
        tip_xy[k] = sim.heading().T @ sim.motion[3:5]
        qpos[k] = sim.d.qpos
    if not all(np.isfinite(x).all() for x in (trace, tip_xy, qpos)):
        raise RuntimeError('Nonfinite rollout')
    np.testing.assert_allclose(sim.d.time, n * DT, atol=1e-9)
    if pulse:
        np.testing.assert_allclose(np.linalg.norm(force_w, axis=1).sum()*DT,
                                   np.linalg.norm(pulse.xy)*pulse.duration)
    return dict(t=(np.arange(n)+1)*DT, cmd=command, trace=trace, tip=tip_xy, qpos=qpos, force=force_w)


def save_csv(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def speed_metrics(run, plan, suite):
    rows, start = [], 0
    for duration, cmd in plan:
        end = start + round(duration/DT)
        if cmd != STOP:
            # Last two seconds of each four-second constant-command interval.
            trace = run['trace'][end-round(2/DT):end]
            means = trace[:, 2:5].mean(0)
            rows.append(dict(suite=suite, vx_cmd=cmd[0], vy_cmd=cmd[1], yaw_cmd=cmd[2], vx=means[0],
                             vy=means[1], yaw=means[2], tip_planar_rmse=np.sqrt((trace[:, :2]**2).sum(1).mean())))
        start = end
    return rows


def response(run, pulse):
    k0 = round(pulse.start/DT)
    k1 = k0 + round(pulse.duration/DT)
    trace = run['trace']
    err = np.linalg.norm(trace[:, :2], axis=1)
    bad = (trace[:, 5] > 60) | (trace[:, 6] < .16)
    stop = round(6/DT)
    ok = (err[k1:stop] < .5) & (trace[k1:stop, 5] < 12) & ~np.logical_or.accumulate(bad)[k1:stop]
    window = round(.2/DT)
    hits = np.flatnonzero(np.lib.stride_tricks.sliding_window_view(ok, window).all(-1))
    return dict(peak_tip_error=err[k0:k1+50].max(), peak_tilt_deg=trace[k0:k1+50, 5].max(),
                recovery_s=(hits[0]+window)*DT if hits.size else None, instability=int(bad.any()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--policy', required=True, type=Path)
    parser.add_argument('--label', required=True)
    parser.add_argument('--ffmpeg', required=True)
    parser.add_argument('--output', type=Path, default=ROOT/'results')
    parser.add_argument('--mount-cm', type=float, default=0., help='Rod offset from the nominal mount, positive forward (cm).')
    args = parser.parse_args()
    out = args.output
    data_dir = out / f'{args.label}_mujoco_curves'
    data_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    actor = torch.jit.load(str(args.policy), map_location='cpu').eval()
    cfg = next(iter(yaml.safe_load((REFERENCE/'config.yaml').read_text()).values()))
    joints = json.loads((REFERENCE/'export_receipt.json').read_text())['joint_names']
    model, xml = build_model((1.5, .480, args.mount_cm / 100, 0.))
    sim = Replay(model, cfg, joints)
    from go2_mujoco_video import render_movie, visual_model
    visual = visual_model(xml)
    speeds, forces = [], []
    for suite, commands, seed in [('forward_reverse', FORWARD, 1201), ('maneuvers', MANEUVERS, 1202)]:
        plan = speed_plan(commands)
        run = rollout(sim, actor, plan, seed)
        np.savez_compressed(data_dir/f'{suite}.npz', **run)
        speeds.extend(speed_metrics(run, plan, suite))
        render_movie(visual, [(run, None, None)], args.label, suite, out, args.ffmpeg, args.mount_cm)
    save_csv(data_dir/'speed_summary.csv', speeds)
    clips = []
    for i, pulse in enumerate(PULSES):
        plan = [(1., STOP), (5., pulse.cmd), (2., STOP)]
        paired = []
        for enabled in (False, True):
            r = rollout(sim, actor, plan, 1800+i, pulse if enabled else None)
            np.savez_compressed(data_dir/f'{pulse.name}_{"on" if enabled else "off"}.npz', **r)
            forces.append(dict(trial=pulse.name, applied=int(enabled), point=pulse.location,
                               vx_cmd=pulse.cmd[0], vy_cmd=pulse.cmd[1], yaw_cmd=pulse.cmd[2],
                               fx_onset_N=pulse.xy[0]*enabled, fy_onset_N=pulse.xy[1]*enabled,
                               impulse_Ns=np.linalg.norm(pulse.xy)*pulse.duration*enabled, **response(r,pulse)))
            paired.append(r)
        free, pushed = paired
        end = round(pulse.start/DT)
        np.testing.assert_array_equal(free['qpos'][:end], pushed['qpos'][:end])
        if np.array_equal(free['qpos'][end:], pushed['qpos'][end:]):
            raise RuntimeError('Force pulse had no effect')
        clips.append((pushed, pulse, free))
    save_csv(data_dir/'force_summary.csv', forces)
    render_movie(visual, clips, args.label, 'force_pulses', out, args.ffmpeg, args.mount_cm)
    (data_dir/'run.json').write_text(json.dumps(dict(policy=str(args.policy.resolve()),
        sha256=hashlib.sha256(args.policy.read_bytes()).hexdigest(), mujoco=mj.__version__, physics_dt=PHYSICS_DT,
        policy_dt=DT, mount_x_cm=args.mount_cm, nominal_rod_m_kg_diameter_m=[1.50,.480,.022], speed_seeds=[1201,1202],
        force_seeds=list(range(1800,1800+len(PULSES))), pulses=[p.__dict__ for p in PULSES],
        trace_columns=['tip_vx_error','tip_vy_error','base_vx','base_vy','yaw_rate','tilt_deg','base_z'],
        tip_columns=['heading_vx','heading_vy'], force_columns=['world_fx_N','world_fy_N','world_fz_N'],
        sample_time='end of control interval', recovery='0.2 s continuously within tip error <0.5 m/s and tilt <12 deg after release, before stop',
        peak_window='pulse onset through one second after release'), indent=2))
    print(data_dir, flush=True)


if __name__ == '__main__':
    main()
