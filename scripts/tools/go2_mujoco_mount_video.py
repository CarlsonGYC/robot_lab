"""Matched native MuJoCo replays with rod velocities for each fore-aft offset."""
from contextlib import ExitStack
import os
from pathlib import Path
import subprocess
import tempfile

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw

from go2_mujoco_video import CANVAS, LEFT, TOP, COMMAND, FG, MUTED, FORCE, add_arrow, font, plot_panel, visual_model
from record_go2_mujoco import PULSES

COLORS = ['#7545a3','#125b87','#bd571c','#16826b','#9a3c5e','#485c32']


def render_mounts(label, offsets, dirs, cases, out, ffmpeg):
    models = [visual_model((d/'model.xml').read_text()) for d in dirs]
    data = [mj.MjData(m) for m in models]
    options = mj.MjvOption()
    options.geomgroup[3] = 0
    camera = mj.MjvCamera()
    camera.azimuth, camera.elevation, camera.distance = 101,-8,2.90
    cols = 2 if len(dirs)<=4 else 3
    w, h = LEFT//cols, 275
    labels = [f'{x:+g} cm' if x else '0 cm' for x in offsets]
    colors = COLORS[:len(offsets)]
    if len(colors)!=len(dirs) or len(dirs)>6:
        raise ValueError('Video supports up to six mounts.')
    outfile = out/f'go2_{label}_mujoco_mount_positions.mp4'
    with tempfile.TemporaryDirectory(dir=out) as tmp, ExitStack() as stack:
        path=Path(tmp)/'video.mp4'
        renderers=[stack.enter_context(mj.Renderer(m,height=h,width=w)) for m in models]
        argv=[ffmpeg,'-nostdin','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24',
              '-s',f'{CANVAS[0]}x{CANVAS[1]}','-r','25','-i','-','-an','-c:v','libx264','-threads','3',
              '-preset','veryfast','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(path)]
        with subprocess.Popen(argv,stdin=subprocess.PIPE) as proc:
            try:
                for case in cases:
                    name, state=case.rsplit('_',1)
                    pulse=next(p for p in PULSES if p.name==name) if state=='on' else None
                    runs=[]
                    for folder in dirs:
                        with np.load(folder/f'{case}.npz') as ds:
                            runs.append(dict(ds))
                    t=runs[0]['t']
                    rows=[]
                    for j,axis in enumerate(('前向','侧向')):
                        series=[(runs[0]['cmd'][:,j],COMMAND)]
                        series.extend((r['tip'][:,j],c) for r,c in zip(runs,colors))
                        rows.append((f'杆端{axis}速度  (m/s)',series,False))
                    rows.extend([
                        ('杆端平面速度误差  (m/s)',[(np.linalg.norm(r['trace'][:,:2],axis=1),c) for r,c in zip(runs,colors)],True),
                        ('杆倾角  (°)',[(r['trace'][:,5],c) for r,c in zip(runs,colors)],True)])
                    if pulse:
                        rows.append(('施加的外力幅值  (N)',[(np.linalg.norm(runs[0]['force'],axis=1),FORCE)],True))
                    legend=[('机身指令',COMMAND),*zip(labels,colors)]
                    plate,xs,axes=plot_panel(t,rows,legend,pulse)
                    fixed=ImageDraw.Draw(plate)
                    fixed.rectangle((0,0,CANVAS[0],TOP-1),fill='#192f39')
                    fixed.text((18,7),f'Go2  /  {label}     杆的前后安装位置',font=font(28),fill='white')
                    fixed.text((20,47),'以原安装点为零，正值向前   ·   同一指令、同一噪声种子',font=font(15),fill='#dce5e3')
                    desc={'cruise_off':'前进 0.8 m/s   ·   无外力','lateral_on':'横移 0.5 m/s   ·   机身向右 50 N',
                          'turn_tip_on':'边走边左转   ·   杆顶向左 10 N'}[case]
                    fixed.text((LEFT+22,24),desc,font=font(21),fill='white')
                    if len(offsets)==5:
                        xx, yy = 2*w+12, TOP+h+80
                        fixed.text((xx,yy),'安装点侧视示意',font=font(17),fill=FG)
                        left, right = xx+10, LEFT-18
                        y = yy+105
                        fixed.rounded_rectangle((left,y,right,y+16),radius=7,fill='#cbd5d3')
                        for pos, color in zip(offsets,colors):
                            px = left+(right-left)*(pos-min(offsets)+2)/(max(offsets)-min(offsets)+4)
                            fixed.line((px,y-38,px,y),fill=color,width=3)
                            fixed.ellipse((px-4,y-3,px+4,y+5),fill=color)
                        fixed.text((left,y+31),'后',font=font(15),fill=MUTED)
                        fixed.text((right,y+31),'前 →',anchor='rt',font=font(15),fill=MUTED)
                    for k in range(1,len(t),2):
                        frame=plate.copy()
                        draw=ImageDraw.Draw(frame)
                        for idx,(r,m,d,renderer) in enumerate(zip(runs,models,data,renderers)):
                            d.qpos[:]=r['qpos'][k]
                            mj.mj_forward(m,d)
                            camera.lookat[:]=[d.qpos[0],d.qpos[1],.87]
                            renderer.update_scene(d,camera=camera,scene_option=options)
                            if np.any(r['force'][k]):
                                anchor=d.site('tip').xpos if pulse.location=='tip' else d.xipos[m.body('base').id]
                                add_arrow(renderer.scene,anchor,r['force'][k])
                            x,y=(idx%cols)*w,TOP+(idx//cols)*(h+43)
                            frame.paste(Image.fromarray(renderer.render()),(x,y))
                            draw.rectangle((x,y+h,x+w-1,y+h+42),fill='#e8eeec')
                            draw.rectangle((x,y+h,x+5,y+h+42),fill=colors[idx])
                            draw.text((x+13,y+h+5),labels[idx],font=font(22),fill=colors[idx])
                        draw.text((CANVAS[0]-20,24),f'{t[k]:.2f} s',font=font(22),anchor='rt',fill='white')
                        vx,vy,wz=runs[0]['cmd'][k]
                        draw.text((16,TOP+650),'当前机身指令',font=font(17),fill=MUTED)
                        draw.text((16,TOP+680),f'vx  {vx:+.2f} m/s     vy  {vy:+.2f} m/s     ωz  {wz:+.2f} rad/s',
                                  font=font(20),fill=FG)
                        for y1,y2 in axes:
                            draw.line((xs[k],y1,xs[k],y2),fill='#393d45',width=2)
                        proc.stdin.write(frame.tobytes())
                proc.stdin.close()
                if proc.wait():
                    raise RuntimeError('Video encoding failed')
            finally:
                if proc.poll() is None:
                    proc.kill()
        os.replace(path,outfile)
    print(outfile,flush=True)
