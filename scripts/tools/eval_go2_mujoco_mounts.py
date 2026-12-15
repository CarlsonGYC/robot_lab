"""Compare fore-aft rod mounts with paired sensor noise, commands and force pulses."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
import yaml

from eval_go2_mujoco import REFERENCE, ROOT, Replay, build_model
from record_go2_mujoco import DT, FORWARD, MANEUVERS, PULSES, STOP, response, rollout, save_csv, speed_metrics, speed_plan

CASES = ('cruise_off', 'lateral_on', 'turn_tip_on')


def run_offset(cm, root, actor, count):
    directory = root / f'x_{cm:+g}cm'
    directory.mkdir(parents=True, exist_ok=True)
    cfg = next(iter(yaml.safe_load((REFERENCE/'config.yaml').read_text()).values()))
    names = json.loads((REFERENCE/'export_receipt.json').read_text())['joint_names']
    x = cm/100
    model, scene = build_model((1.5,.48,x,0.))
    sim = Replay(model,cfg,names)
    sim.reset()
    rod = model.body('back_rod').id
    np.testing.assert_allclose(sim.d.site_xpos[sim.tip]-sim.d.site_xpos[sim.base_site], [x,0,1.557],atol=1e-6)
    np.testing.assert_allclose(sim.d.xipos[rod]-sim.d.site_xpos[sim.base_site],[x,0,.807],atol=1e-6)
    np.testing.assert_allclose(sim.d.geom_xpos[model.body_geomadr[rod]],sim.d.xipos[rod],atol=1e-6)
    (directory/'model.xml').write_text(scene)
    speeds, forces, stops = [], [], []
    for rep in range(count):
        for suite,cmds,seed in [('forward_reverse',FORWARD,1201),('maneuvers',MANEUVERS,1202)]:
            plan = speed_plan(cmds)
            r = rollout(sim,actor,plan,seed+rep*100)
            for row in speed_metrics(r,plan,suite):
                speeds.append(dict(x_cm=cm,rep=rep,**row))
            a = r['trace']
            stops.append(dict(x_cm=cm,rep=rep,suite=suite,stop_tip_mse=(a[-50:,:2]**2).sum(1).mean(),
                              instability=int(((a[:,5]>60)|(a[:,6]<.16)).any())))
        for i,p in enumerate(PULSES):
            plan = [(1.,STOP),(5.,p.cmd),(2.,STOP)]
            for on in (False,True):
                r = rollout(sim,actor,plan,1800+i+rep*100,p if on else None)
                forces.append(dict(x_cm=cm,rep=rep,case=p.name,applied=int(on),**response(r,p)))
                case = f'{p.name}_{"on" if on else "off"}'
                if rep == 0 and case in CASES:
                    np.savez_compressed(directory/f'{case}.npz',**r)
    for name,rows in [('speed',speeds),('force',forces),('stop',stops)]:
        save_csv(directory/f'{name}.csv', rows)
    return directory


def read_rows(directory,name):
    with (directory/f'{name}.csv').open() as f:
        return list(csv.DictReader(f))


def summarize(cm,folder):
    s, f, z = [read_rows(folder,k) for k in ('speed','force','stop')]
    hits = [r for r in f if r['applied']=='1']
    good = [float(r['recovery_s']) for r in hits if r['recovery_s']]
    return dict(x_cm=cm,steady_tip_rmse=np.sqrt(np.mean([float(r['tip_planar_rmse'])**2 for r in s])),
                stop_tip_rmse=np.sqrt(np.mean([float(r['stop_tip_mse']) for r in z])),
                force_peak_tilt_p95=np.percentile([float(r['peak_tilt_deg']) for r in hits],95),
                force_peak_err_p95=np.percentile([float(r['peak_tip_error']) for r in hits],95),
                recovered=len(good),force_trials=len(hits),median_recovery_s=np.median(good) if good else None,
                force_instability=sum(int(r['instability']) for r in hits),
                unforced_instability=sum(int(r['instability']) for r in f if r['applied']=='0')+sum(int(r['instability']) for r in z))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--policy',type=Path,required=True)
    parser.add_argument('--label',required=True)
    parser.add_argument('--offset-cm',type=float,nargs='+',default=[-5,0,5,10])
    parser.add_argument('--repeats',type=int,default=8)
    parser.add_argument('--output',type=Path,default=ROOT/'results')
    parser.add_argument('--ffmpeg',required=True)
    args=parser.parse_args()
    if args.repeats<1 or len(set(args.offset_cm))!=len(args.offset_cm):
        parser.error('Choose distinct offsets and at least one repeat.')
    torch.set_num_threads(1)
    actor=torch.jit.load(str(args.policy),map_location='cpu').eval()
    root=args.output/f'{args.label}_mujoco_mounts'
    dirs=[]
    for cm in args.offset_cm:
        dirs.append(run_offset(cm,root,actor,args.repeats))
        print(f'Completed x={cm:+g} cm',flush=True)
    save_csv(root/'summary.csv',[summarize(cm,d) for cm,d in zip(args.offset_cm,dirs,strict=True)])
    (root/'run.json').write_text(json.dumps(dict(offset_cm=args.offset_cm,repeats=args.repeats,policy=str(args.policy.resolve()),
        sha256=hashlib.sha256(args.policy.read_bytes()).hexdigest(), sim=mj.__version__, policy_dt=DT,
        mount_frame='x forward from nominal mast axis, z=0.057 m at deck relative to base origin', length_m=1.5,
        diameter_m=.022,mass_kg=.48, speed_seeds='1201/1202 + 100*rep',force_seeds='1800 + case_index + 100*rep',
        pulses=[p.__dict__ for p in PULSES],video_repeat=0),indent=2))
    from go2_mujoco_mount_video import render_mounts
    render_mounts(args.label,args.offset_cm,dirs,CASES,args.output,args.ffmpeg)
