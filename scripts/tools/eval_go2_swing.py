"""Measure complete swing apexes at 200 Hz on the MuJoCo fore-aft mount benchmark."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
import yaml

from eval_go2_mujoco import PHYSICS_DT, REFERENCE, Replay, build_model
from record_go2_mujoco import FORWARD, MANEUVERS, PULSES, STOP, response, rollout, save_csv, speed_metrics, speed_plan

LEGS = ('FL', 'FR', 'RL', 'RR')


class FootReplay(Replay):
    def __init__(self, model, cfg, names):
        super().__init__(model, cfg, names)
        self.feet = [int(model.body_geomadr[model.body(f'{leg}_foot').id]) for leg in LEGS]
        assert np.all(model.geom_type[self.feet] == mj.mjtGeom.mjGEOM_SPHERE)
        np.testing.assert_allclose(model.geom_size[self.feet, 0], .022)
        self.heights = []
        # Thigh and shank geoms per leg; the knee is the calf body origin.
        self.floor = model.geom('floor').id
        self.leg_of_geom = np.full(model.ngeom, -1)
        for leg, name in enumerate(LEGS):
            for part in ('thigh', 'calf', 'calflower', 'calflower1'):
                self.leg_of_geom[model.geom_bodyid == model.body(f'{name}_{part}').id] = leg
        self.knees = [model.body(f'{leg}_calf').id for leg in LEGS]
        self.foot_bodies = [model.body(f'{leg}_foot').id for leg in LEGS]
        self.leg_contact, self.knee_z, self.shank_deg = [], [], []

    def reset(self):
        super().reset()
        self.heights.clear()
        self.leg_contact.clear()
        self.knee_z.clear()
        self.shank_deg.clear()

    def physics_step(self, target):
        super().physics_step(target)
        mj.mj_kinematics(self.m, self.d)
        self.heights.append(self.d.geom_xpos[self.feet, 2] - self.m.geom_size[self.feet, 0])
        self.knee_z.append(self.d.xpos[self.knees, 2])
        # Knee (calf origin) to foot origin, degrees above horizontal.
        shank = self.d.xpos[self.foot_bodies] - self.d.xpos[self.knees]
        self.shank_deg.append(np.degrees(np.arctan2(-shank[:, 2], np.linalg.norm(shank[:, :2], axis=1))))
        touching = np.zeros(len(LEGS), bool)
        pairs = self.d.contact.geom[:self.d.ncon]
        for other in np.r_[pairs[pairs[:, 0] == self.floor, 1], pairs[pairs[:, 1] == self.floor, 0]]:
            if self.leg_of_geom[other] >= 0:
                touching[self.leg_of_geom[other]] = True
        self.leg_contact.append(touching)


def swings(heights):
    for foot in range(len(LEGS)):
        a = heights[:, foot]
        edges = np.diff((a > .001).astype(int))
        takeoff = np.flatnonzero(edges == 1) + 1
        landing = np.flatnonzero(edges == -1) + 1
        previous = None
        for start in takeoff:
            idx = landing.searchsorted(start)
            if idx < len(landing) and (landing[idx]-start)*PHYSICS_DT >= .04:
                period = None if previous is None else (start - previous) * PHYSICS_DT
                yield foot, a[start:landing[idx]].max()*1000, period
                previous = start


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--policy', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--mount-cm', type=float, nargs='+', default=[5, 7.5, 10])
    parser.add_argument('--repeats', type=int, default=8)
    parser.add_argument('--seed-offset', type=int, default=0)
    parser.add_argument('--screen', action='store_true', help='Speed and stop trials only.')
    parser.add_argument('--hold-s', type=int, default=4, help='Seconds per command; score swings after 2 s of settling.')
    args = parser.parse_args()
    if args.hold_s < 4 or args.repeats < 1:
        parser.error('Use at least 4 seconds per command and at least one repeat.')
    args.output.mkdir(parents=True, exist_ok=True)
    actor = torch.jit.load(str(args.policy), map_location='cpu').eval()
    torch.set_num_threads(1)
    cfg = next(iter(yaml.safe_load((REFERENCE/'config.yaml').read_text()).values()))
    names = json.loads((REFERENCE/'export_receipt.json').read_text())['joint_names']
    peaks, speeds, forces, stops = defaultdict(list), [], [], []
    cadence, stand, knees = [], [], []
    for cm in args.mount_cm:
        model, _ = build_model((1.5, .48, cm/100, 0.))
        sim = FootReplay(model, cfg, names)
        for rep in range(args.repeats):
            offset = rep*100 + args.seed_offset
            for suite, commands, seed in [('forward_reverse', FORWARD, 1201), ('maneuvers', MANEUVERS, 1202)]:
                plan = speed_plan(commands, args.hold_s)
                run = rollout(sim, actor, plan, seed+offset)
                heights = np.array(sim.heights)
                assert len(heights) == len(run['t'])*4
                leg_contact, knee_z, shank_deg = np.array(sim.leg_contact), np.array(sim.knee_z), np.array(sim.shank_deg)
                for i, cmd in enumerate(commands):
                    start_s = 1 + args.hold_s * i
                    lo = round((start_s + 2) / PHYSICS_DT)
                    hi = round((start_s + args.hold_s) / PHYSICS_DT)
                    raw_takeoffs = np.sum(np.diff((heights[lo:hi] > .001).astype(int), axis=0) == 1, axis=0)
                    for j, leg in enumerate(LEGS):
                        # Stance: sole within 1 mm of the floor, the complement of the swing test.
                        stance = shank_deg[lo:hi, j][heights[lo:hi, j] <= .001]
                        knees.append(dict(cm=cm, rep=rep, vx=cmd[0], vy=cmd[1], yaw=cmd[2], leg=leg,
                                          contact_pct=100*leg_contact[lo:hi, j].mean(),
                                          knee_mean_cm=100*knee_z[lo:hi, j].mean(),
                                          knee_p5_cm=100*np.percentile(knee_z[lo:hi, j], 5),
                                          shank_stance_deg=stance.mean() if len(stance) else np.nan,
                                          shank_stance_p5_deg=np.percentile(stance, 5) if len(stance) else np.nan))
                    periods = [[] for _ in LEGS]
                    counts = [0] * len(LEGS)
                    for foot, mm, period in swings(heights[lo:hi]):
                        counts[foot] += 1
                        if period is not None:
                            periods[foot].append(period)
                        for key in [(cm,cmd,LEGS[foot]),(cm,cmd,'all'),('all',cmd,'all'),('all',cmd,LEGS[foot])]:
                            peaks[key].append(mm)
                    for leg, intervals, count, raw in zip(LEGS, periods, counts, raw_takeoffs, strict=True):
                        cadence.append(dict(cm=cm, rep=rep, vx=cmd[0], vy=cmd[1], yaw=cmd[2], leg=leg,
                                            swings=count, periods=len(intervals), raw_takeoffs=raw, raw_hz=raw/(args.hold_s-2),
                                            median_hz=1/np.median(intervals) if intervals else None))
                speeds.extend(dict(cm=cm, rep=rep, **r) for r in speed_metrics(run, plan, suite))
                # Last second of the two-second stop, after the braking transient.
                stop_heights = heights[-round(1 / PHYSICS_DT):]
                crossings = np.sum(np.diff((stop_heights > .001).astype(int), axis=0) == 1, axis=0)
                for j, leg in enumerate(LEGS):
                    stand.append(dict(cm=cm, rep=rep, suite=suite, leg=leg, raw_takeoffs=crossings[j],
                                      peak_mm=stop_heights[:,j].max()*1000))
                a = run['trace']
                stops.append(dict(cm=cm,rep=rep,suite=suite,stop_mse=(a[-50:,:2]**2).sum(1).mean(),
                                  instability=int(((a[:,5]>60)|(a[:,6]<.16)).any())))
                if cm == 7.5 and rep == 0 and suite == 'forward_reverse':
                    np.savez_compressed(args.output/'forward.npz', **run, foot_height_m=heights)
            if not args.screen:
                for i,p in enumerate(PULSES):
                    run = rollout(sim, actor, [(1.,STOP),(5.,p.cmd),(2.,STOP)], 1800+i+offset, p)
                    forces.append(dict(cm=cm,rep=rep,trial=p.name,**response(run,p)))
    rows = []
    for (mount,cmd,leg), values in peaks.items():
        p10,p50,p90 = np.percentile(values,[10,50,90])
        rows.append(dict(cm=mount, vx=cmd[0], vy=cmd[1], yaw=cmd[2], leg=leg, swings=len(values),
                         p10_mm=p10, median_mm=p50, p90_mm=p90, at_least_30_pct=100*np.mean(np.array(values)>=30)))
    save_csv(args.output/'clearance.csv',rows)
    save_csv(args.output/'cadence.csv',cadence)
    save_csv(args.output/'standing_feet.csv',stand)
    save_csv(args.output/'knee.csv',knees)
    save_csv(args.output/'speed.csv',speeds)
    save_csv(args.output/'stops.csv',stops)
    if forces:
        save_csv(args.output/'forces.csv',forces)
    row = next((r for r in rows if r['cm']=='all' and r['leg']=='all' and (r['vx'],r['vy'],r['yaw'])==(.8,0,0)),None)
    print('0.8 m/s swing apex:', row, flush=True)
    print('Stop RMSE:', np.sqrt(np.mean([r['stop_mse'] for r in stops])), flush=True)
    print('Thigh/shank floor contact, % of time per leg:', np.mean([r['contact_pct'] for r in knees]),
          'max', max(r['contact_pct'] for r in knees), flush=True)
    walking = [r for r in knees if r['leg'] in ('RL', 'RR') and 0 < r['vx'] <= .6 and r['vy'] == r['yaw'] == 0]
    print('Rear stance shank at 0.2-0.6 m/s, deg above horizontal: mean',
          np.nanmean([r['shank_stance_deg'] for r in walking]),
          'p5', np.nanmean([r['shank_stance_p5_deg'] for r in walking]), flush=True)
    (args.output/'run.json').write_text(json.dumps(dict(policy=str(args.policy.resolve()),mount_cm=args.mount_cm,
        repeats=args.repeats,seed_offset=args.seed_offset,mujoco=mj.__version__,physics_dt=PHYSICS_DT,
        hold_s=args.hold_s, measurement='Sole >1 mm for >=40 ms; complete swings after 2 s settling. Cadence is inverse median same-foot takeoff interval.'),indent=2))


if __name__ == '__main__':
    main()
