"""Comprehensive native-MuJoCo showcase video of an exported Go2 rod policy.

Chapters: standing and stopping against earlier policies, actuation delay with and without the rod, command steps,
lateral moves and turns, rapid command changes, force pulses, randomized physics, randomized rods, and a slow-gait
comparison with reference policies. Every chapter shows the simulation next to
its telemetry. Stages: simulate (rollouts to NPZ), render (one MP4 per chapter), concat (title, chapter and
summary cards plus the chapters, in one MP4).
"""
import argparse
import csv
import json
import os
import subprocess
import tempfile
from collections import deque
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
import yaml
from PIL import Image, ImageDraw

from eval_go2_mujoco import REFERENCE, SUBSTEPS, build_model
from eval_go2_swing import LEGS, FootReplay
from go2_mujoco_video import (BASE, BG, CANVAS, COMMAND, CONTROL, FG, FORCE, LEFT, MUTED, TILT, TIP, TOP,
                              add_arrow, axis_limit, font, visual_model)
from record_go2_mujoco import DT, FORWARD, MANEUVERS, PULSES, STOP, response, rollout, speed_plan

HEADER = '#192f39'
KNEE = '#b07a12'
FEET = ('#125b87', '#16826b', '#e08a1e', '#d0347c')
LEG_CN = ('FL', 'FR', 'RL', 'RR')
GRID = ('#7545a3', '#125b87', '#bd571c', '#16826b', '#9a3c5e', '#485c32')
REFS = ('#6f7b85', TIP, BASE)
KNEE_FLOOR_CM = 8.
SHANK_FLOOR_DEG = 30.
CLEARANCE_MM = 30.

COMMAND_CHANGES = [(1., STOP), (2.5, (.4, 0., 0.)), (2.5, (1., 0., 0.)), (2., (-.5, 0., 0.)), (2.5, (.3, .3, 0.)),
                   (2.5, (0., -.5, .5)), (1.5, STOP), (2.5, (.8, 0., -.7)), (2.5, (.2, 0., 0.)), (2., STOP)]
DR_PLAN = [(1., STOP), (3., (.2, 0., 0.)), (3., (.8, 0., 0.)), (3., (0., .5, 0.)), (3., (.6, 0., .7)),
           (3., (-.5, 0., 0.)), (2., STOP)]
GAIT_PLAN = [(1., STOP), (4., (.2, 0., 0.)), (4., (.4, 0., 0.)), (4., (0., .25, 0.)), (4., (0., 0., .8)), (2., STOP)]
NOMINAL_ROD = (1.5, .48, .075, 0.)
NO_ROD = (.05, .01, 0., 0.)  # bare-Go2 stand-in, as in RodDelay training
STAND_PLAN = [(4., STOP), (3., (.5, 0., 0.)), (5., STOP)]
STAND_DELAY_MS = 20
TRACK_PLAN = [(1., STOP), (3., (.3, 0., 0.)), (3., (.6, 0., 0.)), (3., (1., 0., 0.)), (3., (0., .5, 0.)),
              (3., (0., 0., .8)), (2., STOP)]
TRACK_DELAY_MS = 15
STRAIGHT_PLAN = [(1., STOP), (5., (.3, 0., 0.)), (5., (.6, 0., 0.)), (5., (1., 0., 0.)), (2., STOP)]
LOOSE_CLAMP = (40., .3)  # softest RodWobble mount: spring N*m/rad, damper N*m*s/rad
STRAIGHT_SEEDS = range(1208, 1232)
STRAIGHT_PLANTS = [('loose rod', NOMINAL_ROD, LOOSE_CLAMP), ('no rod', NO_ROD, None)]


@dataclass(frozen=True)
class Variant:
    name: str
    detail: str = ''
    rod: tuple = NOMINAL_ROD  # length m, mass kg, mount x m, mount y m
    friction: float | None = None
    payload_kg: float = 0.
    com_x_m: float = 0.
    gain: float = 1.
    link_scale: float = 1.
    delay_ms: int = 0  # joint-command delay; whole 5 ms physics steps
    wobble: tuple | None = None  # rod hinged at the mount: spring N*m/rad, damper N*m*s/rad


PHYSICS = [
    Variant('Nominal', 'Training center'),
    Variant('Low friction μ 0.3', 'Training lower bound', friction=.3),
    Variant('Payload +3 kg', 'Training upper bound', payload_kg=3.),
    Variant('CoM back 5 cm', 'Training boundary', com_x_m=-.05),
    Variant('Motor kp/kd ×0.5', 'Training lower bound', gain=.5),
    Variant('Combined', 'μ.4 · +3kg · −5cm · ×.6 · links×1.3', friction=.4, payload_kg=3., com_x_m=-.05,
            gain=.6, link_scale=1.3),
]
RODS = [
    Variant('Mount −5 cm', '1.50 m / 480 g', rod=(1.5, .48, -.05, 0.)),
    Variant('Mount 0 cm', '1.50 m / 480 g', rod=(1.5, .48, 0., 0.)),
    Variant('Mount +7.5 cm', 'Nominal evaluation', rod=NOMINAL_ROD),
    Variant('Mount +10 cm', '1.50 m / 480 g', rod=(1.5, .48, .1, 0.)),
    Variant('1.40 m / 430 g', 'Mount +7.5 cm', rod=(1.4, .43, .075, 0.)),
    Variant('1.60 m / 530 g', 'Mount +7.5 cm', rod=(1.6, .53, .075, 0.)),
]
DELAYS = [
    Variant('Rod · 0 ms', '1.50 m / 480 g, mount +7.5 cm'),
    Variant('Rod · 20 ms', '1.50 m / 480 g, mount +7.5 cm', delay_ms=20),
    Variant('Rod · 30 ms', '1.50 m / 480 g, mount +7.5 cm', delay_ms=30),
    Variant('No rod · 0 ms', 'Bare Go2 (5 cm, 10 g stub)', rod=NO_ROD),
    Variant('No rod · 20 ms', 'Bare Go2 (5 cm, 10 g stub)', rod=NO_ROD, delay_ms=20),
    Variant('No rod · 30 ms', 'Bare Go2 (5 cm, 10 g stub)', rod=NO_ROD, delay_ms=30),
]
CHAPTERS = {
    'standing_compare': ('Standing still and stopping', f'Stand 4 s, walk 0.5 m/s, stop; {STAND_DELAY_MS} ms command delay and sensor noise; earlier policy vs new'),
    'track_compare': ('Speed tracking and foot placement', f'Forward 0.3 / 0.6 / 1.0 m/s, lateral 0.5 m/s, turn 0.8 rad/s; {TRACK_DELAY_MS} ms delay; earlier policy vs new'),
    'straight_walk': ('Straight walking and heading', 'Forward 0.3 / 0.6 / 1.0 m/s, zero turn command; loose rod clamp and no rod; fixed camera'),
    'delay_norod': ('Actuation delay, with and without the rod', '0, 20 and 30 ms joint-command delay on the rod and on a bare Go2; same command and noise seed'),
    'forward_reverse': ('Forward and backward', '0.2 → 1.0 m/s steps, then backward 0.3 / 0.5 m/s, 4 s each'),
    'maneuvers': ('Lateral and turning', 'Lateral ±0.25 / ±0.5 m/s, in-place turn ±0.8 rad/s, walking while turning'),
    'command_changes': ('Command changes', 'Acceleration, hard stop, 1.0 → −0.5 m/s reversal, diagonal, lateral plus turning'),
    'force_pulses': ('External force pushes', 'Six 0.3 s pushes on trunk or rod tip; gray line is the no-force control (same seed)'),
    'physics_dr': ('Domain randomization: physics', 'Friction, payload, CoM, motor gains and their combination; same command and noise seed'),
    'rod_dr': ('Domain randomization: rod', 'Mount −5 to +10 cm, rod length 1.4 to 1.6 m, mass 430 to 530 g'),
    'gait_compare': ('Slow gait and leg posture', 'Side-view comparison: rear shank angle in stance, trunk height, foot clearance'),
}


# ----------------------------------------------------------------------------- simulation
def instrument(sim, delay_ms):
    """Delay joint targets by whole physics steps and log the per-step target and body rate.

    A target computed at policy step k reaches the PD controller delay_ms later, as in eval_go2_delay.py.
    """
    steps, rest = divmod(delay_ms, 5)
    assert not rest, 'Delays are whole 5 ms physics steps'
    reset, physics_step, policy_target = sim.reset, sim.physics_step, sim.policy_target
    queue = deque()
    sim.targets, sim.body_rate, sim.foot_x = [], [], []
    feet = [sim.m.body(f'{leg}_foot').id for leg in LEG_CN]

    def delayed_reset():
        reset()
        queue.clear()
        queue.extend(sim.home.copy() for _ in range(steps))
        sim.targets.clear()
        sim.body_rate.clear()
        sim.foot_x.clear()

    def delayed_step(target):
        queue.append(target)
        physics_step(queue.popleft())

    def logged_target(*args):
        sim.body_rate.append(float(np.linalg.norm(sim.d.qvel[3:6])))
        rot = sim.d.xmat[sim.base].reshape(3, 3)
        sim.foot_x.append(((sim.d.xpos[feet] - sim.d.xpos[sim.base]) @ rot)[:, 0])  # trunk frame
        previous, target = policy_target(*args)
        sim.targets.append(target.copy())
        return previous, target

    sim.reset, sim.physics_step, sim.policy_target = delayed_reset, delayed_step, logged_target


def make_sim(variant, cfg, names):
    model, xml = build_model(variant.rod, wobble=variant.wobble)
    if variant.friction is not None:
        model.geom_friction[:, 0] = variant.friction
    base = model.body('base').id
    if variant.payload_kg:
        scale = 1 + variant.payload_kg / model.body_mass[base]
        model.body_mass[base] *= scale
        model.body_inertia[base] *= scale
    model.body_ipos[base, 0] += variant.com_x_m
    if variant.link_scale != 1:
        links = [i for i in range(1, model.nbody) if model.body(i).name not in ('base', 'back_rod')]
        model.body_mass[links] *= variant.link_scale
        model.body_inertia[links] *= variant.link_scale
    sim = FootReplay(model, cfg, names)
    sim.kp, sim.kd = sim.kp * variant.gain, sim.kd * variant.gain
    mj.mj_setConst(model, sim.d)
    instrument(sim, variant.delay_ms)
    return sim, xml


def run_case(sim, actor, plan, seed, pulse=None):
    run = rollout(sim, actor, plan, seed, pulse)
    n = len(run['t'])
    run['foot_mm'] = np.array(sim.heights).clip(min=0) * 1000  # physics rate
    run['knee_cm'] = np.array(sim.knee_z).reshape(n, SUBSTEPS, 4)[:, -1] * 100
    run['leg_contact'] = np.array(sim.leg_contact).reshape(n, SUBSTEPS, 4).any(1)
    # Knee-to-foot line above horizontal; stance is the sole within 1 mm of the floor.
    run['shank_deg'] = np.array(sim.shank_deg).reshape(n, SUBSTEPS, 4)[:, -1]
    run['stance'] = np.array(sim.heights).reshape(n, SUBSTEPS, 4)[:, -1] <= .001
    run['plan_s'] = np.array([d for d, _ in plan])
    targets = np.array(sim.targets)
    run['target_step'] = np.r_[0., np.abs(np.diff(targets, axis=0)).max(1)]  # largest joint-target jump, rad
    run['body_rate'] = np.array(sim.body_rate)
    feet = np.array(sim.foot_x)
    run['foot_gap_cm'] = 100 * (feet[:, :2].mean(1) - feet[:, 2:].mean(1))  # front pair to rear pair, fore-aft
    return run


def save_runs(path, runs, meta=None):
    arrays = {f'{i}/{k}': v for i, r in enumerate(runs) for k, v in r.items()}
    np.savez_compressed(path, meta=json.dumps(meta or {}), **arrays)


def load_runs(path):
    with np.load(path) as data:
        meta = json.loads(str(data['meta']))
        runs = {}
        for key in data.files:
            if key != 'meta':
                i, name = key.split('/', 1)
                runs.setdefault(int(i), {})[name] = data[key]
    return [runs[i] for i in sorted(runs)], meta


def simulate(args, chapters):
    cfg = next(iter(yaml.safe_load((REFERENCE/'config.yaml').read_text()).values()))
    names = json.loads((REFERENCE/'export_receipt.json').read_text())['joint_names']
    torch.set_num_threads(1)
    actor = torch.jit.load(str(args.policy), map_location='cpu').eval()
    nominal = Variant('Nominal', rod=(1.5, .48, args.mount_cm/100, 0.))
    data = args.out/'data'
    data.mkdir(parents=True, exist_ok=True)
    for chapter in chapters:
        if chapter in ('forward_reverse', 'maneuvers', 'command_changes'):
            sim, _ = make_sim(nominal, cfg, names)
            plan = {'forward_reverse': speed_plan(FORWARD), 'maneuvers': speed_plan(MANEUVERS),
                    'command_changes': COMMAND_CHANGES}[chapter]
            seed = {'forward_reverse': 1201, 'maneuvers': 1202, 'command_changes': 1203}[chapter]
            save_runs(data/f'{chapter}.npz', [run_case(sim, actor, plan, seed)])
        elif chapter == 'force_pulses':
            sim, _ = make_sim(nominal, cfg, names)
            runs, summary = [], []
            for i, pulse in enumerate(PULSES):
                plan = [(1., STOP), (5., pulse.cmd), (2., STOP)]
                free = run_case(sim, actor, plan, 1800+i)
                pushed = run_case(sim, actor, plan, 1800+i, pulse)
                runs += [pushed, free]
                summary.append(response(pushed, pulse))
            save_runs(data/f'{chapter}.npz', runs, dict(responses=summary))
        elif chapter in ('standing_compare', 'track_compare'):
            plan, delay, seed = ((STAND_PLAN, STAND_DELAY_MS, 1206) if chapter == 'standing_compare' else
                                 (TRACK_PLAN, TRACK_DELAY_MS, 1207))
            runs, labels, always = [], [], []
            for rod, where in ((NOMINAL_ROD, 'rod'), (NO_ROD, 'no rod')):
                for label, path in [*args.stand_compare, (args.label, args.policy)]:
                    policy = torch.jit.load(str(path), map_location='cpu').eval()
                    sim, _ = make_sim(Variant(label, rod=rod, delay_ms=delay), cfg, names)
                    runs.append(run_case(sim, policy, plan, seed))
                    labels.append((label, where))
                    # Exports before the command_threshold field kept the 0.05 default.
                    always.append(float(getattr(policy, 'threshold', .05)) < 0)
            save_runs(data/f'{chapter}.npz', runs, dict(labels=labels, always_smoothed=always))
        elif chapter == 'straight_walk':
            runs, labels, sweep = [], [], []
            for where, rod, wobble in STRAIGHT_PLANTS:
                for label, path in [*args.stand_compare, (args.label, args.policy)]:
                    policy = torch.jit.load(str(path), map_location='cpu').eval()
                    sim, _ = make_sim(Variant(label, rod=rod, wobble=wobble, delay_ms=TRACK_DELAY_MS), cfg, names)
                    runs.append(run_case(sim, policy, STRAIGHT_PLAN, 1208))
                    labels.append((label, where))
                    # The shown seed is one draw; the sweep gives the spread over sensor-noise seeds.
                    walked = [heading_track(run_case(sim, policy, STRAIGHT_PLAN, seed)) for seed in STRAIGHT_SEEDS]
                    end = int(np.searchsorted(runs[-1]['t'], sum(d for d, _ in STRAIGHT_PLAN[:-1]))) - 1
                    sweep.append(dict(label=label, where=where, heading=[float(h[end]) for _, h, _, _ in walked],
                                      offset=[float(o[end]) for _, _, o, _ in walked]))
            save_runs(data/f'{chapter}.npz', runs, dict(labels=labels, sweep=sweep))
        elif chapter in ('physics_dr', 'rod_dr', 'delay_norod'):
            variants = {'physics_dr': PHYSICS, 'rod_dr': RODS, 'delay_norod': DELAYS}[chapter]
            runs = []
            for v in variants:
                sim, _ = make_sim(v, cfg, names)
                runs.append(run_case(sim, actor, DR_PLAN, 1204))
            save_runs(data/f'{chapter}.npz', runs)
        elif chapter == 'gait_compare':
            runs = []
            for label, path in [*args.compare, (args.label, args.policy)]:
                policy = torch.jit.load(str(path), map_location='cpu').eval()
                sim, _ = make_sim(nominal, cfg, names)
                runs.append(run_case(sim, policy, GAIT_PLAN, 1205))
            save_runs(data/f'{chapter}.npz', runs, dict(labels=[c[0] for c in args.compare] + [args.label]))
        print(f'simulated {chapter}', flush=True)


# ----------------------------------------------------------------------------- drawing helpers
def heading_deg(qpos):
    w, x, y, z = qpos[3:7]
    return np.degrees(np.arctan2(2*(w*z + x*y), 1 - 2*(y*y + z*z)))


def encoder(ffmpeg, path):
    argv = [ffmpeg, '-nostdin', '-hide_banner', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
            '-s', f'{CANVAS[0]}x{CANVAS[1]}', '-r', '25', '-i', '-', '-an', '-c:v', 'libx264', '-threads', '2',
            '-preset', 'veryfast', '-crf', '20', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(path)]
    return subprocess.Popen(argv, stdin=subprocess.PIPE)


def header(image, title, subtitle, detail=''):
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, CANVAS[0], TOP-1), fill=HEADER)
    draw.text((18, 8), title, font=font(29), fill='white')
    draw.text((20, 48), subtitle, font=font(14), fill='#c3d1d4')
    if detail:
        start = max(LEFT+22, 18 + draw.textlength(title, font=font(29)) + 36)
        size = 21
        while draw.textlength(detail, font=font(size)) > CANVAS[0]-130-start and size > 12:
            size -= 1
        draw.text((start, 36), detail, font=font(size), anchor='lm', fill='white')


def plot_rows(image, t, rows, legend, shade=None, x0=LEFT+77, x1=CANVAS[0]-24, y_top=114, y_bottom=CANVAS[1]-47,
              xlabel=True):
    """rows: (title, [(values, color, width, step)], unilateral, limits or None). Returns x positions and row spans."""
    draw = ImageDraw.Draw(image)
    span = t[-1] - t[0]
    xs = x0 + (x1-x0)*(t - t[0])/span
    step = 1 if span <= 10 else 2 if span <= 24 else 5
    ticks = np.arange(np.ceil(t[0]/step)*step, t[-1]+1e-6, step)
    row_h = (y_bottom-y_top)/len(rows)
    spans = []
    for index, (title, series, unilateral, limits) in enumerate(rows):
        start = round(y_top + index*row_h)
        top, bottom = start+31, round(start+row_h)-9
        draw.text((LEFT+22, start-3), title, font=font(17), fill=FG)
        lo, hi = limits or axis_limit([v for v, *_ in series], unilateral)

        def convert(v, lo=lo, hi=hi, top=top, bottom=bottom):
            return bottom - (bottom-top)*(np.clip(v, lo, hi)-lo)/(hi-lo)
        if shade:
            a0, a1 = (x0 + (x1-x0)*(s - t[0])/span for s in shade)
            draw.rectangle((a0, top, a1, bottom), fill='#f5dedb')
        for tick in ticks:
            x = x0 + (x1-x0)*(tick - t[0])/span
            draw.line((x, top, x, bottom), fill='#e3e9e8')
        for yval in ([lo, (lo+hi)/2, hi] if unilateral else [lo, 0., hi]):
            y = convert(yval)
            draw.line((x0, y, x1, y), fill='#ced8d8')
            draw.text((x0-8, y), f'{yval:g}', font=font(13), anchor='rm', fill=MUTED)
        for values, color, width, stepped in series:
            ys = convert(values)
            if stepped:
                points = [(x0, ys[0])]
                for idx in np.flatnonzero(np.diff(values)):
                    points += [(xs[idx], ys[idx]), (xs[idx], ys[idx+1])]
                points.append((x1, ys[-1]))
                draw.line(points, fill=color, width=width)
                continue
            # NaN values leave gaps, e.g. stance-only series.
            finite = np.isfinite(ys)
            for segment in np.split(np.arange(len(ys)), np.flatnonzero(np.diff(finite.astype(int))) + 1):
                if finite[segment[0]] and len(segment) > 1:
                    draw.line(list(zip(xs[segment].tolist(), ys[segment].tolist())), fill=color, width=width)
        spans.append((top, bottom))
    for tick in ticks:
        x = x0 + (x1-x0)*(tick - t[0])/span
        draw.text((x, y_bottom+1), f'{tick:g}', font=font(14), anchor='mt', fill=MUTED)
    if xlabel:
        draw.text((x1, y_bottom+18), 'Trial time (s)', font=font(15), anchor='rt', fill=MUTED)
    lx = LEFT+22
    for label, color in legend:
        draw.line((lx, 92, lx+21, 92), fill=color, width=3)
        draw.text((lx+27, 92), label, font=font(15), anchor='lm', fill=FG)
        lx += 38 + draw.textlength(label, font=font(15))
    return xs, spans


def badge(draw, x, y, text, color=FORCE, size=18):
    width = draw.textlength(text, font=font(size))
    draw.rounded_rectangle((x, y, x+width+18, y+size+12), radius=5, fill=color)
    draw.text((x+9, y+3), text, font=font(size), fill='white')


def cadence_hz(foot_mm, end, window_s=2.):
    """Mean per-foot takeoff rate over the trailing window at the physics rate."""
    n = round(window_s / (DT/SUBSTEPS))
    seg = foot_mm[max(0, end-n):end] > 1.
    if len(seg) < n // 2:
        return 0.
    takeoffs = (np.diff(seg.astype(int), axis=0) == 1).sum(0)
    return takeoffs.mean() / (len(seg)*DT/SUBSTEPS)


def foot_strip(draw, foot_mm, end, box, window_s=3.):
    x0, y0, x1, y1 = box
    n = round(window_s/(DT/SUBSTEPS))
    seg = foot_mm[max(0, end-n):end]
    lo, hi = 0., 60.
    draw.rectangle(box, fill='#ffffff', outline='#d5dedd')
    for v in (0, CLEARANCE_MM, hi):
        y = y1 - (y1-y0)*(v-lo)/(hi-lo)
        draw.line((x0, y, x1, y), fill='#283648' if v == CLEARANCE_MM else '#e3e9e8', width=1)
        draw.text((x0-6, y), f'{v:g}', font=font(12), anchor='rm', fill=MUTED)
    if len(seg) > 1:
        xs = x1 - (x1-x0)*(len(seg)-1-np.arange(len(seg)))/(n-1)
        for j in range(4):
            ys = y1 - (y1-y0)*(np.clip(seg[:, j], lo, hi)-lo)/(hi-lo)
            draw.line(list(zip(xs.tolist(), ys.tolist())), fill=FEET[j], width=2)


def command_text(cmd):
    vx, vy, w = cmd
    return f'vx {vx:+.2f} m/s    vy {vy:+.2f} m/s    ωz {w:+.2f} rad/s'


# ----------------------------------------------------------------------------- single-policy chapters
def single_rows(run, pulse=None, free=None):
    cmd, a = run['cmd'], run['trace']
    rows = []
    for j, title in enumerate(('Forward velocity  vx  (m/s)', 'Lateral velocity  vy  (m/s)')):
        rows.append((title, [(cmd[:, j], COMMAND, 2, True), (run['tip'][:, j], TIP, 1, False),
                             (a[:, 2+j], BASE, 2, False)], False, None))
    rows.append(('Yaw rate  ωz  (rad/s)', [(cmd[:, 2], COMMAND, 2, True), (a[:, 4], BASE, 2, False)], False, None))
    rows.append(('Rod tilt  (°)', [(a[:, 5], TILT, 2, False)], True, None))
    rows.append(('Trunk height / lowest knee  (cm)', [(a[:, 6]*100, BASE, 2, False),
                                         (run['knee_cm'].min(1), KNEE, 2, False),
                                         (np.full(len(a), KNEE_FLOOR_CM), '#9aa5ab', 1, False)], True, (0., 32.)))
    legend = [('Command', COMMAND), ('Trunk', BASE), ('Rod tip', TIP), ('Tilt', TILT), ('Lowest knee', KNEE)]
    if pulse:
        rows.append(('Rod-tip planar velocity error  (m/s)', [(np.linalg.norm(free['trace'][:, :2], axis=1), CONTROL, 1, False),
                                         (np.linalg.norm(a[:, :2], axis=1), TIP, 2, False)], True, None))
        rows.append(('Applied force magnitude  (N)', [(np.linalg.norm(run['force'], axis=1), FORCE, 2, False)], True, None))
        legend += [('No-force control', CONTROL), ('Force', FORCE)]
    return rows, legend


def render_single(chapter, clips, args, proc, model, mount_cm):
    data = mj.MjData(model)
    options = mj.MjvOption()
    options.geomgroup[3] = 0
    wide_cam, close_cam = mj.MjvCamera(), mj.MjvCamera()
    wide_cam.azimuth, wide_cam.elevation, wide_cam.distance = 112, -11, 2.9
    close_cam.elevation, close_cam.distance = -7, .95
    title, _ = CHAPTERS[chapter]
    subtitle = f'Native MuJoCo   ·   1.50 m / 480 g   ·   mount x = {mount_cm:+g} cm   ·   50 Hz policy   ·   training-matched sensor noise'
    with mj.Renderer(model, height=300, width=LEFT) as wide, mj.Renderer(model, height=236, width=LEFT) as close:
        for index, (run, pulse, free) in enumerate(clips):
            t = run['t']
            plate = Image.new('RGB', CANVAS, BG)
            rows, legend = single_rows(run, pulse, free)
            shade = (pulse.start, pulse.start+pulse.duration) if pulse else None
            xs, spans = plot_rows(plate, t, rows, legend, shade)
            if pulse:
                point = 'trunk CoM' if pulse.location == 'base' else 'rod tip'
                xy = np.array(pulse.xy)
                direction = ('forward' if xy[0] > 0 else 'backward') if xy[0] else ('left' if xy[1] > 0 else 'right')
                detail = f'Push {index+1}/{len(clips)}   {point}, {direction} {np.linalg.norm(xy):g} N × {pulse.duration:.2f} s'
            else:
                detail = CHAPTERS[chapter][1]
            header(plate, title, f'Go2  /  {args.label}   ·   ' + subtitle, detail)
            fixed = ImageDraw.Draw(plate)
            strip_title = 'Foot clearance · last 3 s  (mm)'
            fixed.text((16, 672), strip_title, font=font(14), fill=MUTED)
            lx = 16 + fixed.textlength(strip_title, font=font(14)) + 22
            for j in range(4):
                fixed.line((lx, 681, lx+16, 681), fill=FEET[j], width=3)
                fixed.text((lx+20, 681), LEG_CN[j], font=font(13), anchor='lm', fill=FG)
                lx += 52
            fixed.line((lx+6, 681, lx+22, 681), fill='#283648', width=1)
            fixed.text((lx+26, 681), '30 mm', font=font(13), anchor='lm', fill=FG)
            for k in range(1, len(t), 2):
                frame = plate.copy()
                draw = ImageDraw.Draw(frame)
                data.qpos[:] = run['qpos'][k]
                mj.mj_forward(model, data)
                force = run['force'][k]
                pushing = bool(np.any(force))
                close_cam.azimuth = heading_deg(data.qpos) + 100
                for renderer, cam, z, y in ((wide, wide_cam, .88, TOP), (close, close_cam, .2, TOP+300)):
                    cam.lookat[:] = [data.qpos[0], data.qpos[1], z]
                    renderer.update_scene(data, camera=cam, scene_option=options)
                    if pushing:
                        anchor = data.site('tip').xpos if pulse.location == 'tip' else data.xipos[model.body('base').id]
                        add_arrow(renderer.scene, anchor, force)
                    frame.paste(Image.fromarray(renderer.render()), (0, y))
                draw.text((CANVAS[0]-19, 24), f'{t[k]:5.2f} s', font=font(22), anchor='rt', fill='white')
                if pushing:
                    badge(draw, 15, TOP+12, 'Force applied')
                touching = [LEG_CN[j] for j in range(4) if run['leg_contact'][k, j]]
                if touching:
                    badge(draw, 15, TOP+312, 'Shank contact ' + ' '.join(touching))
                draw.text((16, 612), 'Command  ' + command_text(run['cmd'][k]), font=font(19), fill=FG)
                end = (k+1)*SUBSTEPS
                hz = cadence_hz(run['foot_mm'], end)
                stats = (f'Trunk height {run["trace"][k, 6]*100:4.1f} cm     Lowest knee {run["knee_cm"][k].min():4.1f} cm'
                         f'     Foot cadence {hz:.1f} Hz' if hz else
                         f'Trunk height {run["trace"][k, 6]*100:4.1f} cm     Lowest knee {run["knee_cm"][k].min():4.1f} cm     Standing')
                draw.text((16, 642), stats, font=font(16), fill=MUTED)
                foot_strip(draw, run['foot_mm'], end, (44, 696, 624, 806))
                for top, bottom in spans:
                    draw.line((xs[k], top, xs[k], bottom), fill='#393d45', width=2)
                proc.stdin.write(frame.tobytes())


# ----------------------------------------------------------------------------- grid chapters (domain randomization)
def render_grid(chapter, runs, variants, args, proc, models, meta=None):
    datas = [mj.MjData(m) for m in models]
    options = mj.MjvOption()
    options.geomgroup[3] = 0
    cam = mj.MjvCamera()
    if chapter == 'rod_dr':
        cam.elevation, cam.distance, look_z = -8, 2.9, .87
    else:
        cam.elevation, cam.distance, look_z = -9, 1.45, .32
    cols, w, h = 3, LEFT//3, 248
    title, detail = CHAPTERS[chapter]
    t = runs[0]['t']
    plate = Image.new('RGB', CANVAS, BG)
    rows = []
    if chapter in ('standing_compare', 'track_compare'):
        return render_compare(chapter, runs, variants, args, proc, models, cam, options, plate, cols, w, h, meta)
    for j, name in enumerate(('Trunk forward velocity  vx  (m/s)', 'Trunk lateral velocity  vy  (m/s)')):
        rows.append((name, [(runs[0]['cmd'][:, j], COMMAND, 2, True)] +
                     [(r['trace'][:, 2+j], c, 2, False) for r, c in zip(runs, GRID)], False, None))
    rows.append(('Yaw rate  ωz  (rad/s)', [(runs[0]['cmd'][:, 2], COMMAND, 2, True)] +
                 [(r['trace'][:, 4], c, 2, False) for r, c in zip(runs, GRID)], False, None))
    rows.append(('Rod tilt  (°)', [(r['trace'][:, 5], c, 2, False) for r, c in zip(runs, GRID)], True, None))
    rows.append(('Trunk height  (cm)', [(r['trace'][:, 6]*100, c, 2, False) for r, c in zip(runs, GRID)], True, (0., 32.)))
    rows.append(('Lowest knee  (cm)', [(np.full(len(t), KNEE_FLOOR_CM), '#9aa5ab', 1, False)] +
                 [(r['knee_cm'].min(1), c, 2, False) for r, c in zip(runs, GRID)], True, (0., 20.)))
    legend = [('Command', COMMAND)] + [(f'{i+1}', c) for i, c in enumerate(GRID)]
    xs, spans = plot_rows(plate, t, rows, legend)
    header(plate, title, f'Go2  /  {args.label}   ·   Native MuJoCo   ·   50 Hz policy   ·   same command sequence, same sensor-noise seed', detail)
    fixed = ImageDraw.Draw(plate)
    for idx, (v, color) in enumerate(zip(variants, GRID)):
        x, y = (idx % cols)*w, TOP + (idx//cols)*(h+44)
        fixed.rectangle((x, y+h, x+w-1, y+h+43), fill='#e8eeec')
        fixed.rectangle((x, y+h, x+5, y+h+43), fill=color)
        fixed.text((x+12, y+h+3), f'{idx+1}  {v.name}', font=font(17), fill=color)
        size = 12
        while fixed.textlength(v.detail, font=font(size)) > w-18 and size > 9:
            size -= 1
        fixed.text((x+12, y+h+25), v.detail, font=font(size), fill=MUTED)
    note = {'physics_dr': 'Training randomization ranges: friction 0.3–1.6 · trunk payload −1 to +3 kg · CoM ±5 cm · kp/kd ×0.5–2 · link mass ×0.7–1.3',
            'rod_dr': 'Training randomization ranges: rod length 1.4–1.6 m · mass 430–530 g · mount x ±3 cm, y ±1.5 cm (−5, +7.5, +10 cm lie outside the training range)',
            'delay_norod': f'Training: {args.training_note} · rl_sar on the Go2 adds about 6–15 ms'}[chapter]
    fixed.text((16, 790), note, font=font(12), fill=MUTED)
    with ExitStack() as stack:
        renderers = [stack.enter_context(mj.Renderer(m, height=h, width=w)) for m in models]
        for k in range(1, len(t), 2):
            frame = plate.copy()
            draw = ImageDraw.Draw(frame)
            for idx, (r, m, d, renderer) in enumerate(zip(runs, models, datas, renderers)):
                d.qpos[:] = r['qpos'][k]
                mj.mj_forward(m, d)
                cam.azimuth = 101 if chapter == 'rod_dr' else heading_deg(d.qpos) + 100
                cam.lookat[:] = [d.qpos[0], d.qpos[1], look_z]
                renderer.update_scene(d, camera=cam, scene_option=options)
                x, y = (idx % cols)*w, TOP + (idx//cols)*(h+44)
                frame.paste(Image.fromarray(renderer.render()), (x, y))
                if r['leg_contact'][k].any():
                    badge(draw, x+6, y+6, 'Shank contact', size=14)
                if r['trace'][k, 6] < .16 or r['trace'][k, 5] > 60:
                    badge(draw, x+6, y+30, 'Unstable', size=14)
            draw.text((CANVAS[0]-19, 24), f'{t[k]:5.2f} s', font=font(22), anchor='rt', fill='white')
            draw.text((16, 742), 'Current command  ' + command_text(runs[0]['cmd'][k]), font=font(18), fill=FG)
            for top, bottom in spans:
                draw.line((xs[k], top, xs[k], bottom), fill='#393d45', width=2)
            proc.stdin.write(frame.tobytes())


def window_mean(run, values, cmd):
    """Mean over the last 2 s of the plan segment commanding cmd."""
    hit = np.flatnonzero(np.all(np.isclose(run['cmd'], cmd), axis=1))
    return float(np.mean(values[hit[-100:]]))


def render_compare(chapter, runs, variants, args, proc, models, cam, options, plate, cols, w, h, meta=None):
    """Grid: earlier policies and the candidate (columns) with and without the rod (rows)."""
    datas = [mj.MjData(m) for m in models]
    t = runs[0]['t']
    lines = lambda key, scale=1.: [(r[key] * scale if isinstance(key, str) else r['trace'][:, key] * scale, c, 2, False)
                                   for r, c in zip(runs, GRID)]
    if chapter == 'standing_compare':
        rows = [('Largest joint-target change per policy step  (rad)', lines('target_step'), True, (0., 1.5)),
                ('Trunk angular rate  (rad/s)', lines('body_rate'), True, (0., 5.)),
                ('Trunk forward velocity  vx  (m/s)', [(runs[0]['cmd'][:, 0], COMMAND, 2, True)] + lines(2), False, None),
                ('Rod / trunk tilt  (°)', lines(5), True, None),
                ('Trunk height  (cm)', lines(6, 100.), True, (0., 32.))]
        delay = STAND_DELAY_MS
    else:
        rows = [('Trunk forward velocity  vx  (m/s)', [(runs[0]['cmd'][:, 0], COMMAND, 2, True)] + lines(2), False, None),
                ('Trunk lateral velocity  vy  (m/s)', [(runs[0]['cmd'][:, 1], COMMAND, 2, True)] + lines(3), False, None),
                ('Yaw rate  ωz  (rad/s)', [(runs[0]['cmd'][:, 2], COMMAND, 2, True)] + lines(4), False, None),
                ('Front-to-rear foot spacing  (cm; r53 33–38 in stance)', [(np.full(len(t), 33.), '#9aa5ab', 1, False),
                                                                          (np.full(len(t), 38.), '#9aa5ab', 1, False)]
                 + lines('foot_gap_cm'), True, (15., 50.)),
                ('Trunk height  (cm)', lines(6, 100.), True, (0., 32.))]
        delay = TRACK_DELAY_MS
    legend = [('Command', COMMAND)] + [(f'{i+1}', c) for i, c in enumerate(GRID[:len(runs)])]
    xs, spans = plot_rows(plate, t, rows, legend)
    title, detail = CHAPTERS[chapter]
    header(plate, title, f'Go2  ·  Native MuJoCo  ·  50 Hz policy  ·  {delay} ms joint-command delay  ·  training-level sensor noise  ·  same seed', detail)
    fixed = ImageDraw.Draw(plate)
    for idx, ((label, where), color) in enumerate(zip(variants, GRID)):
        x, y = (idx % cols)*w, TOP + (idx//cols)*(h+44)
        fixed.rectangle((x, y+h, x+w-1, y+h+43), fill='#e8eeec')
        fixed.rectangle((x, y+h, x+5, y+h+43), fill=color)
        size = 17
        while fixed.textlength(f'{idx+1}  {label}', font=font(size)) > w-18 and size > 11:
            size -= 1
        fixed.text((x+12, y+h+3), f'{idx+1}  {label}', font=font(size), fill=color)
        r = runs[idx]
        if chapter == 'standing_compare':
            text = f'{where} · standing target jump RMS {np.sqrt(np.mean(np.square(r["target_step"][50:200]))):.3f} rad'
        else:
            fast = window_mean(r, r['trace'][:, 2], (1., 0., 0.))
            lateral = window_mean(r, r['trace'][:, 3], (0., .5, 0.))
            gap = window_mean(r, r['foot_gap_cm'], (.6, 0., 0.))
            text = f'{where} · vx {fast:.2f} · vy {lateral:.2f} · feet {gap:.0f} cm'
        size = 12
        while fixed.textlength(text, font=font(size)) > w-18 and size > 9:
            size -= 1
        fixed.text((x+12, y+h+25), text, font=font(size), fill=MUTED)
    if chapter == 'track_compare':
        note = ('Panels: vx under the 1.0 m/s command, vy under 0.5 m/s lateral, foot spacing at 0.6 m/s (last 2 s of each). '
                'Spacing: fore-aft distance between the front and rear foot pairs in the trunk frame.')
    elif all(meta['always_smoothed']):
        note = 'All policies keep the action smoothing on at every command, as rl_sar runs them (threshold −1).'
    else:
        note = ('Policies exported before 51015 switch the action smoothing off below 0.05 m/s; later ones keep it on at every '
                'command, as rl_sar runs them (threshold −1).')
    fixed.text((16, 790), note, font=font(12), fill=MUTED)
    with ExitStack() as stack:
        renderers = [stack.enter_context(mj.Renderer(m, height=h, width=w)) for m in models]
        for k in range(1, len(t), 2):
            frame = plate.copy()
            draw = ImageDraw.Draw(frame)
            for idx, (r, m, d, renderer) in enumerate(zip(runs, models, datas, renderers)):
                d.qpos[:] = r['qpos'][k]
                mj.mj_forward(m, d)
                cam.azimuth = heading_deg(d.qpos) + 100
                cam.lookat[:] = [d.qpos[0], d.qpos[1], .32]
                renderer.update_scene(d, camera=cam, scene_option=options)
                x, y = (idx % cols)*w, TOP + (idx//cols)*(h+44)
                frame.paste(Image.fromarray(renderer.render()), (x, y))
                if r['trace'][k, 6] < .16 or r['trace'][k, 5] > 60:
                    badge(draw, x+6, y+30, 'Unstable', size=14)
            draw.text((CANVAS[0]-19, 24), f'{t[k]:5.2f} s', font=font(22), anchor='rt', fill='white')
            draw.text((16, 742), 'Current command  ' + command_text(runs[0]['cmd'][k]), font=font(18), fill=FG)
            for top, bottom in spans:
                draw.line((xs[k], top, xs[k], bottom), fill='#393d45', width=2)
            proc.stdin.write(frame.tobytes())


def heading_track(run):
    """Heading change (deg) and sideways offset (m) from the pose where the first walking command began."""
    k0 = int(np.flatnonzero(np.any(run['cmd'] != 0, axis=1))[0])
    psi = np.unwrap(np.radians([heading_deg(q) for q in run['qpos']]))
    psi0 = psi[k0]
    rel = run['qpos'][:, :2] - run['qpos'][k0, :2]
    lateral = -rel[:, 0]*np.sin(psi0) + rel[:, 1]*np.cos(psi0)
    return k0, np.degrees(psi - psi0), lateral, psi0


def rgba(hex_color, alpha=1.):
    return np.array([int(hex_color[i:i+2], 16)/255 for i in (1, 3, 5)] + [alpha], dtype=np.float32)


def add_segment(scene, a, b, color, width):
    geom = scene.geoms[scene.ngeom]
    mj.mjv_initGeom(geom, mj.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).ravel(), color)
    mj.mjv_connector(geom, mj.mjtGeom.mjGEOM_CAPSULE, width, np.asarray(a, float), np.asarray(b, float))
    scene.ngeom += 1


def render_straight(runs, variants, args, proc, models):
    """Grid like the tracking chapter, but the camera keeps the start heading, the floor shows the straight line
    the robot faced when it started walking, and the trail shows where it went."""
    datas = [mj.MjData(m) for m in models]
    options = mj.MjvOption()
    options.geomgroup[3] = 0
    cam = mj.MjvCamera()
    cam.elevation, cam.distance = -30, 2.3
    cols, w, h = 3, LEFT//3, 248
    t = runs[0]['t']
    tracks = [heading_track(r) for r in runs]
    zero = (np.zeros(len(t)), COMMAND, 2, True)
    rows = [('Heading change since the walk began  (°, + = left)', [zero] + [(tr[1], c, 2, False) for tr, c in zip(tracks, GRID)], False, None),
            ('Sideways offset from the start line  (m, + = left)', [zero] + [(tr[2], c, 2, False) for tr, c in zip(tracks, GRID)], False, None),
            ('Trunk forward velocity  vx  (m/s)', [(runs[0]['cmd'][:, 0], COMMAND, 2, True)] +
             [(r['trace'][:, 2], c, 2, False) for r, c in zip(runs, GRID)], False, None)]
    plate = Image.new('RGB', CANVAS, BG)
    legend = [('Command (straight)', COMMAND)] + [(f'{i+1}', c) for i, c in enumerate(GRID[:len(runs)])]
    xs, spans = plot_rows(plate, t, rows, legend)
    title, detail = CHAPTERS['straight_walk']
    header(plate, title, f'Go2  ·  Native MuJoCo  ·  50 Hz policy  ·  {TRACK_DELAY_MS} ms joint-command delay  ·  training-level sensor noise  ·  same seed', detail)
    fixed = ImageDraw.Draw(plate)
    for idx, ((label, where), color) in enumerate(zip(variants, GRID)):
        x, y = (idx % cols)*w, TOP + (idx//cols)*(h+44)
        fixed.rectangle((x, y+h, x+w-1, y+h+43), fill='#e8eeec')
        fixed.rectangle((x, y+h, x+5, y+h+43), fill=color)
        size = 17
        while fixed.textlength(f'{idx+1}  {label}', font=font(size)) > w-18 and size > 11:
            size -= 1
        fixed.text((x+12, y+h+3), f'{idx+1}  {label}', font=font(size), fill=color)
        text = f'{where} · heading {tracks[idx][1][-1]:+.0f}° · offset {tracks[idx][2][-1]:+.2f} m'
        size = 12
        while fixed.textlength(text, font=font(size)) > w-18 and size > 9:
            size -= 1
        fixed.text((x+12, y+h+25), text, font=font(size), fill=MUTED)
    fixed.text((16, 790), args.straight_note, font=font(12), fill=MUTED)
    line = rgba('#f4f1e8')
    with ExitStack() as stack:
        renderers = [stack.enter_context(mj.Renderer(m, height=h, width=w)) for m in models]
        for k in range(1, len(t), 2):
            frame = plate.copy()
            draw = ImageDraw.Draw(frame)
            for idx, (r, (k0, _, _, psi0), m, d, renderer) in enumerate(zip(runs, tracks, models, datas, renderers)):
                d.qpos[:] = r['qpos'][k]
                mj.mj_forward(m, d)
                start = r['qpos'][k0, :2]
                ahead = np.array([np.cos(psi0), np.sin(psi0)])
                # Follow the robot but keep the start heading, so a turn shows as the robot rotating on screen.
                cam.azimuth = np.degrees(psi0)
                cam.lookat[:] = [*d.qpos[:2], .25]
                renderer.update_scene(d, camera=cam, scene_option=options)
                scene = renderer.scene
                add_segment(scene, [*(start - .5*ahead), .003], [*(start + 14*ahead), .003], line, .012)
                trail = r['qpos'][k0:k+1:5, :2] if k > k0 else np.empty((0, 2))
                for a, b in zip(trail[:-1], trail[1:]):
                    if scene.ngeom < scene.maxgeom:
                        add_segment(scene, [*a, .005], [*b, .005], rgba(GRID[idx]), .01)
                x, y = (idx % cols)*w, TOP + (idx//cols)*(h+44)
                frame.paste(Image.fromarray(renderer.render()), (x, y))
                if r['trace'][k, 6] < .16 or r['trace'][k, 5] > 60:
                    badge(draw, x+6, y+30, 'Unstable', size=14)
            draw.text((CANVAS[0]-19, 24), f'{t[k]:5.2f} s', font=font(22), anchor='rt', fill='white')
            draw.text((16, 742), 'Current command  ' + command_text(runs[0]['cmd'][k]), font=font(18), fill=FG)
            for top, bottom in spans:
                draw.line((xs[k], top, xs[k], bottom), fill='#393d45', width=2)
            proc.stdin.write(frame.tobytes())


def straight_sweep_card(sweep, args):
    """Heading change at the end of the 15 s walk for every sensor-noise seed, per policy and plant."""
    image = Image.new('RGB', CANVAS, BG)
    walk_s = sum(d for d, c in STRAIGHT_PLAN if any(c))
    header(image, f'Straight walking: heading change after {walk_s:g} s, {len(STRAIGHT_SEEDS)} sensor-noise seeds',
           f'Native MuJoCo  ·  forward 0.3 / 0.6 / 1.0 m/s, 5 s each, zero turn command  ·  {TRACK_DELAY_MS} ms delay  ·  '
           'one dot per seed, + = turned left  ·  bar: mean  ·  band: mean ± 1 sd')
    draw = ImageDraw.Draw(image)
    lo, hi = -60., 60.
    x0, x1 = 470, CANVAS[0] - 70
    to_x = lambda v: x0 + (x1 - x0) * (np.clip(v, lo, hi) - lo) / (hi - lo)
    labels = list(dict.fromkeys(e['label'] for e in sweep))
    top, row_h = 150, 88
    rows = [e for where in dict.fromkeys(e['where'] for e in sweep) for e in sweep if e['where'] == where]
    for i, e in enumerate(rows):
        y = top + i*row_h + (30 if i >= len(labels) else 0)
        color = GRID[labels.index(e['label'])]
        h = np.array(e['heading'])
        draw.text((40, y-14), e['label'], font=font(21), fill=color)
        draw.text((40, y+14), f"{e['where']}  ·  mean {h.mean():+.1f}°  ·  sd {h.std():.1f}°", font=font(15), fill=MUTED)
        draw.line((x0, y, x1, y), fill='#ced8d8', width=2)
        draw.rectangle((to_x(h.mean() - h.std()), y-17, to_x(h.mean() + h.std()), y+17), fill='#e1e7e6')
        for j, v in enumerate(h):
            cx, cy = to_x(v), y + (j % 3 - 1) * 7
            draw.ellipse((cx-5, cy-5, cx+5, cy+5), fill=color)
        draw.line((to_x(h.mean()), y-24, to_x(h.mean()), y+24), fill=COMMAND, width=3)
    bottom = top + (len(rows)-1)*row_h + 30 + 40
    for tick in range(int(lo), int(hi)+1, 15):
        x = to_x(tick)
        draw.line((x, top-30, x, bottom-14), fill='#9aa5ab' if tick == 0 else '#e3e9e8', width=2 if tick == 0 else 1)
        draw.text((x, bottom-8), f'{tick:+d}°' if tick else '0°', font=font(15), anchor='mt', fill=MUTED)
    draw.text((16, 790), 'Sensor noise makes every run wander a little; a policy without a left-right bias averages to zero. '
              'Robot-to-robot asymmetry on the real Go2 adds a constant offset that the simulation does not include.',
              font=font(12), fill=MUTED)
    return image


# ----------------------------------------------------------------------------- gait comparison
def render_gait(runs, labels, args, proc, model):
    data = mj.MjData(model)
    options = mj.MjvOption()
    options.geomgroup[3] = 0
    cam = mj.MjvCamera()
    cam.elevation, cam.distance = -4, 1.05
    h, bar = 190, 38
    title, detail = CHAPTERS['gait_compare']
    t = runs[0]['t']
    steps_per_s = round(1/DT)
    with mj.Renderer(model, height=h, width=LEFT) as renderer:
        start = 1.
        for duration, cmd in [(d, c) for d, c in GAIT_PLAN if c != STOP]:
            lo, hi = round(start*steps_per_s), round((start+duration)*steps_per_s)
            start += duration
            window = slice(lo, hi)
            fast = slice(lo*SUBSTEPS, hi*SUBSTEPS)
            tw, tf = t[window], np.arange(lo*SUBSTEPS+1, hi*SUBSTEPS+1)*DT/SUBSTEPS
            plate = Image.new('RGB', CANVAS, BG)
            rows = []
            for leg, name in ((3, 'RR shank angle in stance  (° above horizontal; gray = 30° training floor)'),
                              (2, 'RL shank angle in stance  (° above horizontal)')):
                rows.append((name, [(np.full(len(tw), SHANK_FLOOR_DEG), '#9aa5ab', 1, False)] +
                             [(np.where(r['stance'][window, leg], r['shank_deg'][window, leg], np.nan), c, 2, False)
                              for r, c in zip(runs, REFS)], True, (0., 60.)))
            rows.append(('Trunk height  (cm)', [(r['trace'][window, 6]*100, c, 2, False) for r, c in zip(runs, REFS)],
                         True, (18., 32.)))
            for leg, name in ((3, 'RR foot clearance  (mm)'), (0, 'FL foot clearance  (mm)')):
                rows.append((name, [(np.full(len(tf), CLEARANCE_MM), COMMAND, 1, False)] +
                             [(r['foot_mm'][fast, leg], c, 2, False) for r, c in zip(runs, REFS)], True, (0., 60.)))
            # plot_rows uses the first series' time base, so the physics-rate rows get their own x mapping.
            xs, spans = plot_rows(plate, tw, rows[:3], list(zip(labels, REFS)), xlabel=False,
                                  y_bottom=round(114 + (CANVAS[1]-47-114)*3/5))
            plot_rows(plate, tf, rows[3:], [], y_top=round(114 + (CANVAS[1]-47-114)*3/5)+18)
            what = {(.2, 0., 0.): 'Forward 0.2 m/s', (.4, 0., 0.): 'Forward 0.4 m/s', (0., .25, 0.): 'Lateral 0.25 m/s',
                    (0., 0., .8): 'In-place left turn 0.8 rad/s'}[tuple(cmd)]
            header(plate, title, 'Go2   ·   Native MuJoCo   ·   right-side view (follows trunk heading)   ·   same command, same noise seed', f'Command  {what}')
            fixed = ImageDraw.Draw(plate)
            stats = []
            for r in runs:
                hz = cadence_hz(r['foot_mm'][:hi*SUBSTEPS], hi*SUBSTEPS, duration-1)
                contact = 100*r['leg_contact'][lo+steps_per_s:hi].any(1).mean()
                settled = slice(lo+steps_per_s, hi)
                rear = np.where(r['stance'][settled, 2:], r['shank_deg'][settled, 2:], np.nan)
                stats.append((hz, contact, r['trace'][settled, 6].mean()*100, np.nanmean(rear)))
            for i, (label, color, (hz, contact, z, shank)) in enumerate(zip(labels, REFS, stats)):
                y = TOP + i*(h+bar)
                fixed.rectangle((0, y+h, LEFT-1, y+h+bar-1), fill='#e8eeec')
                fixed.rectangle((0, y+h, 5, y+h+bar-1), fill=color)
                fixed.text((14, y+h+7), label, font=font(18), fill=color)
                text = f'{hz:.1f} Hz  ·  trunk {z:.1f} cm  ·  rear shank {shank:.0f}°  ·  shank contact {contact:.0f}%'
                x = 14 + fixed.textlength(label, font=font(18)) + 18
                size = 15
                while size > 10 and x + fixed.textlength(text, font=font(size)) > LEFT - 10:
                    size -= 1
                fixed.text((x, y+h+9), text, font=font(size), fill=FG)
            for k in range(lo+1, hi, 2):
                frame = plate.copy()
                draw = ImageDraw.Draw(frame)
                for i, r in enumerate(runs):
                    data.qpos[:] = r['qpos'][k]
                    mj.mj_forward(model, data)
                    cam.azimuth = heading_deg(data.qpos) + 90
                    cam.lookat[:] = [data.qpos[0], data.qpos[1], .2]
                    renderer.update_scene(data, camera=cam, scene_option=options)
                    y = TOP + i*(h+bar)
                    frame.paste(Image.fromarray(renderer.render()), (0, y))
                    touching = [LEG_CN[j] for j in range(4) if r['leg_contact'][k, j]]
                    if touching:
                        badge(draw, 10, y+8, 'Shank contact ' + ' '.join(touching), size=15)
                draw.text((CANVAS[0]-19, 24), f'{t[k]:5.2f} s', font=font(22), anchor='rt', fill='white')
                draw.text((16, 760), 'Command  ' + command_text(runs[0]['cmd'][k]), font=font(18), fill=FG)
                x = xs[0] + (xs[-1]-xs[0])*(k-lo)/(hi-lo-1)
                for top, bottom in spans:
                    draw.line((x, top, x, bottom), fill='#393d45', width=2)
                fy0 = round(114 + (CANVAS[1]-47-114)*3/5) + 18
                row_h = (CANVAS[1]-47-fy0)/2
                for j in range(2):
                    draw.line((x, round(fy0+j*row_h)+31, x, round(fy0+(j+1)*row_h)-9), fill='#393d45', width=2)
                proc.stdin.write(frame.tobytes())


# ----------------------------------------------------------------------------- cards
def write_still(proc, image, seconds):
    raw = image.tobytes()
    for _ in range(round(seconds*25)):
        proc.stdin.write(raw)


def title_card(args):
    image = Image.new('RGB', CANVAS, HEADER)
    draw = ImageDraw.Draw(image)
    draw.text((80, 120), f'Go2 with rod  ·  {args.label}', font=font(54), fill='white')
    draw.text((82, 200), 'Native MuJoCo evaluation: simulation view + telemetry plots', font=font(30), fill='#c3d1d4')
    draw.text((82, 262), f'200 Hz physics · 50 Hz policy · training-matched sensor noise and encoder bias · rod 1.50 m / 480 g · mount +{args.mount_cm:g} cm',
              font=font(17), fill='#9fb4b8')
    desc_x = 130 + max(draw.textlength(CHAPTERS[key][0], font=font(26)) for key in args.chapters) + 36
    for i, key in enumerate(args.chapters):
        name, desc = CHAPTERS[key]
        y = 330 + i*min(58, 450 // len(args.chapters))
        draw.text((82, y), f'{i+1}', font=font(30), fill='#e0a040')
        draw.text((130, y), name, font=font(26), fill='white')
        size = 17
        while draw.textlength(desc, font=font(size)) > CANVAS[0]-24-desc_x and size > 11:
            size -= 1
        draw.text((desc_x, y+7), desc, font=font(size), fill='#c3d1d4')
    return image


def chapter_card(index, key):
    name, desc = CHAPTERS[key]
    image = Image.new('RGB', CANVAS, HEADER)
    draw = ImageDraw.Draw(image)
    draw.text((CANVAS[0]//2, 330), f'{index}', font=font(64), anchor='mm', fill='#e0a040')
    draw.text((CANVAS[0]//2, 420), name, font=font(44), anchor='mm', fill='white')
    draw.text((CANVAS[0]//2, 485), desc, font=font(22), anchor='mm', fill='#c3d1d4')
    return image


def table(directory, name):
    path = directory/f'{name}.csv'
    if not path.exists():
        return None
    with path.open() as f:
        return list(csv.DictReader(f))


def summary_metrics(directory):
    cmd = lambda r, keys=('vx', 'vy', 'yaw'): tuple(round(float(r[k]), 3) for k in keys)
    out = {}
    with np.load(directory/'forward.npz') as d:
        q, c = d['qpos'], d['cmd']
    speed = np.linalg.norm(c[:, :2], axis=1)
    out['trunk'] = '–'.join(f'{q[(speed >= a) & (speed < b), 2].mean():.3f}' for a, b in ((.15, .5), (.5, 1.05)))
    cad = table(directory, 'cadence')
    walk = [(.2, 0., 0.), (.4, 0., 0.), (.6, 0., 0.), (.8, 0., 0.), (1., 0., 0.)]
    hz = [np.median([float(r['median_hz']) for r in cad if cmd(r) == w and r['median_hz']]) for w in walk]
    out['hz'] = f'{min(hz):.2f}–{max(hz):.2f}'
    clr = next(r for r in table(directory, 'clearance') if r['cm'] == 'all' and r['leg'] == 'all' and cmd(r) == (.8, 0., 0.))
    out['apex'] = f'{float(clr["median_mm"]):.0f} mm / {float(clr["at_least_30_pct"]):.0f}%'
    knee = table(directory, 'knee')
    if knee:
        moving = [r for r in knee if cmd(r) != (0., 0., 0.)]
        per_leg = {leg: np.mean([float(r['contact_pct']) for r in moving if r['leg'] == leg]) for leg in LEGS}
        worst = max(per_leg, key=per_leg.get)
        out['contact'] = f'{per_leg[worst]:.0f}% ({LEG_CN[LEGS.index(worst)]})' if per_leg[worst] >= .5 else '0%'
        slow = [r for r in knee if cmd(r) == (.2, 0., 0.) and r['leg'] in ('RL', 'RR')]
        out['knee'] = f'{min(np.median([float(r["knee_p5_cm"]) for r in slow if r["leg"] == l]) for l in ("RL", "RR")):.1f} cm'
        walking = [r for r in knee if cmd(r) in ((.2, 0., 0.), (.4, 0., 0.), (.6, 0., 0.)) and r['leg'] in ('RL', 'RR')]
        if 'shank_stance_deg' in knee[0]:
            mean = np.nanmean([float(r['shank_stance_deg']) for r in walking])
            p5 = np.nanmean([float(r['shank_stance_p5_deg']) for r in walking])
            out['shank'] = f'{mean:.0f}° (p5 {p5:.0f}°)'
        else:
            out['shank'] = '—'
    else:
        out['contact'] = out['knee'] = out['shank'] = '—'
    spd = table(directory, 'speed')
    track = []
    for w, axis in (((.2, 0., 0.), 'vx'), ((.4, 0., 0.), 'vx'), ((0., .5, 0.), 'vy')):
        track.append(np.mean([float(r[axis]) for r in spd if cmd(r, ('vx_cmd', 'vy_cmd', 'yaw_cmd')) == w]))
    out['track'] = ' / '.join(f'{v:.2f}' for v in track)
    forces = table(directory, 'forces')
    out['push'] = f'{sum(1 for r in forces if r["recovery_s"])}/{len(forces)}'
    stand = table(directory, 'standing_feet')
    out['stand'] = f'{np.mean([float(r["raw_takeoffs"]) for r in stand]):.2f}'
    return out


def summary_card(args):
    image = Image.new('RGB', CANVAS, BG)
    header(image, 'Summary  ·  held-out-seed evaluation (4 repeats × 3 mount positions, 10 s per command)', 'Native MuJoCo   ·   noise seeds unseen in training   ·   6 force pushes × 4 repeats × 3 mount positions')
    draw = ImageDraw.Draw(image)
    columns = [(label, summary_metrics(Path(path))) for label, path in args.summary]
    rows = [('Trunk height walking (m), slow / fast', 'trunk'), ('Per-foot cadence (Hz), 0.2–1.0 m/s', 'hz'),
            ('0.8 m/s foot apex / fraction ≥30 mm', 'apex'), ('Thigh/shank ground contact (worst leg)', 'contact'),
            ('Rear shank angle in stance, 0.2–0.6 m/s', 'shank'), ('0.2 m/s rear knee height p5 (lower side)', 'knee'),
            ('Actual speed: cmd 0.2 / 0.4 fwd, 0.5 lateral', 'track'), ('External force recovery', 'push'),
            ('Foot lifts when standing (count / foot / s)', 'stand')]
    x0, widths, y0, row_h = 40, [430, 300, 300, 300], 104, 60
    draw.rectangle((x0, y0, x0+sum(widths), y0+row_h), fill='#dfe7e6')
    x = x0 + widths[0]
    for i, (label, _) in enumerate(columns):
        draw.text((x+16, y0+20), label, font=font(21), fill=REFS[i] if i < len(REFS) else FG)
        x += widths[i+1]
    for r, (name, key) in enumerate(rows):
        y = y0 + (r+1)*row_h
        if r % 2:
            draw.rectangle((x0, y, x0+sum(widths), y+row_h), fill='#eef3f2')
        draw.text((x0+14, y+21), name, font=font(18), fill=FG)
        x = x0 + widths[0]
        for i, (_, metrics) in enumerate(columns):
            best = i == len(columns)-1
            if best:
                draw.rectangle((x, y, x+widths[i+1], y+row_h), outline=BASE, width=0)
            draw.text((x+16, y+19), metrics[key], font=font(21 if best else 20), fill=BASE if best else FG)
            x += widths[i+1]
    draw.rectangle((x0+sum(widths[:-1]), y0, x0+sum(widths), y0+row_h*(len(rows)+1)), outline=BASE, width=3)
    notes = ['Contact: any thigh or shank geometry touching the floor, as a share of time under each motion command; '
             'worst leg averaged over all commands.',
             'Shank angle: knee-to-foot line above horizontal while that foot is down (mean, and p5 = 5th percentile); '
             'the Go2 default stance is 38°.',
             'Knee height p5: 5th percentile of the knee-joint height over the last 8 s of the 0.2 m/s command. '
             'Speeds: mean over the last 2 s of each command.']
    for i, note in enumerate(notes):
        draw.text((x0, y0 + row_h*(len(rows)+1) + 16 + 22*i), note, font=font(15), fill=MUTED)
    return image


# ----------------------------------------------------------------------------- stages
def render(args, chapter):
    parts = args.out/'parts'
    parts.mkdir(parents=True, exist_ok=True)
    runs, meta = load_runs(args.out/'data'/f'{chapter}.npz')
    nominal_xml = build_model((1.5, .48, args.mount_cm/100, 0.))[1]
    with tempfile.TemporaryDirectory(dir=parts) as temp:
        path = Path(temp)/'part.mp4'
        with encoder(args.ffmpeg, path) as proc:
            try:
                if chapter in ('forward_reverse', 'maneuvers', 'command_changes'):
                    render_single(chapter, [(runs[0], None, None)], args, proc, visual_model(nominal_xml), args.mount_cm)
                elif chapter == 'force_pulses':
                    clips = [(runs[2*i], p, runs[2*i+1]) for i, p in enumerate(PULSES)]
                    render_single(chapter, clips, args, proc, visual_model(nominal_xml), args.mount_cm)
                elif chapter in ('physics_dr', 'rod_dr', 'delay_norod'):
                    variants = {'physics_dr': PHYSICS, 'rod_dr': RODS, 'delay_norod': DELAYS}[chapter]
                    models = [visual_model(build_model(v.rod)[1]) for v in variants]
                    render_grid(chapter, runs, variants, args, proc, models)
                elif chapter in ('standing_compare', 'track_compare'):
                    labels = [tuple(x) for x in meta['labels']]
                    models = [visual_model(build_model(NOMINAL_ROD if where == 'rod' else NO_ROD)[1]) for _, where in labels]
                    render_grid(chapter, runs, labels, args, proc, models, meta)
                elif chapter == 'straight_walk':
                    labels = [tuple(x) for x in meta['labels']]
                    plants = {where: (rod, wobble) for where, rod, wobble in STRAIGHT_PLANTS}
                    models = [visual_model(build_model(*plants[where])[1]) for _, where in labels]
                    render_straight(runs, labels, args, proc, models)
                    write_still(proc, straight_sweep_card(meta['sweep'], args), 8.)
                elif chapter == 'gait_compare':
                    render_gait(runs, meta['labels'], args, proc, visual_model(nominal_xml))
                proc.stdin.close()
                if proc.wait():
                    raise RuntimeError('ffmpeg failed')
            finally:
                if proc.poll() is None:
                    proc.kill()
        os.replace(path, parts/f'{chapter}.mp4')
    print(f'rendered {chapter}', flush=True)


def concat(args):
    parts = args.out/'parts'
    stills = []
    with tempfile.TemporaryDirectory(dir=parts) as temp:
        temp = Path(temp)
        cards = [('title', title_card(args), 5.)]
        cards += [(f'card_{key}', chapter_card(i+1, key), 1.6) for i, key in enumerate(args.chapters)]
        if args.summary:
            cards.append(('summary', summary_card(args), 10.))
        for name, image, seconds in cards:
            path = temp/f'{name}.mp4'
            with encoder(args.ffmpeg, path) as proc:
                write_still(proc, image, seconds)
                proc.stdin.close()
                if proc.wait():
                    raise RuntimeError('ffmpeg failed')
            image.save(parts/f'{name}.png')
            stills.append(path)
        order = [stills[0]]
        for i, key in enumerate(args.chapters):
            order += [stills[i+1], parts/f'{key}.mp4']
        if args.summary:
            order.append(stills[-1])
        listing = temp/'list.txt'
        listing.write_text(''.join(f"file '{p.resolve()}'\n" for p in order))
        output = args.out/f'go2_{args.tag}_mujoco_showcase.mp4'
        subprocess.run([args.ffmpeg, '-nostdin', '-hide_banner', '-loglevel', 'error', '-y', '-f', 'concat', '-safe', '0',
                        '-i', str(listing), '-c', 'copy', '-movflags', '+faststart', str(output)], check=True)
    print(output, flush=True)


def pair(text):
    label, _, value = text.partition('=')
    if not value:
        raise argparse.ArgumentTypeError('Use LABEL=PATH')
    return label, Path(value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--policy', required=True, type=Path)
    parser.add_argument('--label', required=True, help='Display name, e.g. "48014 KneeFirm".')
    parser.add_argument('--tag', required=True, help='File tag, e.g. 48014.')
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--ffmpeg', required=True)
    parser.add_argument('--mount-cm', type=float, default=7.5)
    parser.add_argument('--compare', type=pair, action='append', default=[],
                        help='LABEL=POLICY for the gait comparison; the candidate is drawn last.')
    parser.add_argument('--stand-compare', type=pair, action='append', default=[],
                        help='LABEL=POLICY shown beside the candidate in the standing and tracking chapters (two).')
    parser.add_argument('--training-note', default='joint-command delay 0–30 ms per robot, 32% of robots without the rod',
                        help='How the candidate trained, shown under the delay chapter.')
    parser.add_argument('--straight-note', default='Commands are in the trunk frame and nothing holds the heading, as on the robot.',
                        help='Footnote under the straight-walking chapter.')
    parser.add_argument('--summary', type=pair, action='append', default=[],
                        help='LABEL=HELD_OUT_DIR from eval_go2_swing.py; the candidate column last.')
    parser.add_argument('--stage', choices=('simulate', 'render', 'concat'), required=True)
    parser.add_argument('--chapter', action='append', choices=list(CHAPTERS), help='Default: all chapters.')
    args = parser.parse_args()
    args.chapters = args.chapter or list(CHAPTERS)
    if 'gait_compare' in args.chapters and len(args.compare) != 2:
        parser.error('The gait comparison takes two --compare policies.')
    if {'standing_compare', 'track_compare', 'straight_walk'} & set(args.chapters) and len(args.stand_compare) != 2:
        parser.error('The standing comparison takes two --stand-compare policies.')
    if args.stage == 'simulate':
        simulate(args, args.chapters)
    elif args.stage == 'render':
        for chapter in args.chapters:
            render(args, chapter)
    else:
        args.chapters = list(CHAPTERS)
        concat(args)


if __name__ == '__main__':
    main()
