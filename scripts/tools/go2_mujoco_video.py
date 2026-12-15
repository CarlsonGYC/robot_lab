"""Render synchronized MuJoCo replays and telemetry into H.264 videos."""
import os
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path

import mujoco as mj
import numpy as np
import trimesh
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation
from robot_lab.assets import ROBOT_LAB_ASSETS_DIR


def visual_model(source):
    xml = ET.fromstring(source)
    assets = ET.SubElement(xml, 'asset')
    ET.SubElement(assets, 'texture', name='tiles', type='2d', builtin='checker', width='256', height='256',
                  rgb1='.52 .58 .62', rgb2='.67 .71 .73')
    ET.SubElement(assets, 'texture', type='skybox', builtin='gradient', width='128', height='768',
                  rgb1='.35 .48 .58', rgb2='.73 .80 .83')
    ET.SubElement(assets, 'material', name='ground', texture='tiles', texrepeat='2 2', texuniform='true')
    xml.find(".//geom[@name='floor']").set('material', 'ground')
    visual = ET.SubElement(xml, 'visual')
    ET.SubElement(visual, 'headlight', ambient='.36 .36 .36', diffuse='.54 .54 .54')
    ET.SubElement(visual, 'global', offwidth='640', offheight='480')
    base = xml.find(".//body[@name='base']")
    for body in base.iter('body'):
        if body.get('name') != 'back_rod':
            for geom in body.findall('geom'):
                geom.set('group', '3')
    urdf = ROBOT_LAB_ASSETS_DIR / 'Robots/unitree/go2_description'
    blob = {}
    for link in ET.parse(urdf / 'urdf/go2_description.urdf').findall('link'):
        elem = link.find('visual')
        if elem is None:
            continue
        name = link.get('name')
        path = Path(elem.find('geometry/mesh').get('filename')).name
        mesh = Path(path).stem
        key = f'{mesh}.stl'
        if key not in blob:
            geom = trimesh.load_scene(urdf / 'meshes' / path, process=False).to_geometry()
            blob[key] = geom.export(file_type='stl')
            ET.SubElement(assets, 'mesh', name=mesh, file=key)
        origin = elem.find('origin')
        quat = Rotation.from_euler('xyz', np.fromstring(origin.get('rpy'), sep=' ')).as_quat(scalar_first=True)
        color = ('.62 .67 .70 1' if name == 'base' or 'thigh' in name else '.21 .24 .27 1')
        ET.SubElement(xml.find(f".//body[@name='{name}']"), 'geom', type='mesh', mesh=mesh, rgba=color,
                      pos=origin.get('xyz'), quat=' '.join(map(str, quat)), mass='0', contype='0', conaffinity='0')
    return mj.MjModel.from_xml_string(ET.tostring(xml, encoding='unicode'), assets=blob)

CANVAS = (1408, 816)
LEFT = 640
TOP = 72
FG = '#1e3039'
MUTED = '#556971'
BG = '#f6f8f7'
BASE = '#007b85'
TIP = '#be541f'
COMMAND = '#283648'
TILT = '#6d4e96'
CONTROL = '#6f7b85'
FORCE = '#af3444'


@lru_cache
def font(size):
    face = ImageFont.truetype('/usr/share/fonts/google-noto-sans-cjk-vf-fonts/NotoSansCJK-VF.ttc', size, index=2)
    face.set_variation_by_axes([450])
    return face


def axis_limit(arrays, unilateral):
    low = min(v.min() for v in arrays)
    high = max(v.max() for v in arrays)
    bound = max(abs(low), abs(high), .2) * 1.06
    scale = 10. ** np.floor(np.log10(bound))
    limit = np.ceil(bound/scale*2) * scale/2
    return (0 if unilateral else -limit), limit


def chart(run, pulse, free):
    t, cmd, a = run['t'], run['cmd'], run['trace']
    rows = []
    for j, title in enumerate(('前向速度  vx  (m/s)', '侧向速度  vy  (m/s)')):
        rows.append((title, [(cmd[:, j], COMMAND), (run['tip'][:, j], TIP), (a[:, 2+j], BASE)], False))
    rows.append(('偏航角速度  ωz  (rad/s)', [(cmd[:, 2], COMMAND), (a[:, 4], BASE)], False))
    rows.append(('杆倾角  (°)', [(a[:, 5], TILT)], True))
    if pulse:
        rows.extend([
            ('杆端平面速度误差  (m/s)', [(np.linalg.norm(free['trace'][:, :2], axis=1), CONTROL),
                                  (np.linalg.norm(a[:, :2], axis=1), TIP)], True),
            ('施加的外力幅值  (N)', [(np.linalg.norm(run['force'], axis=1), FORCE)], True)])
    legend = [('指令',COMMAND),('机身',BASE),('杆端',TIP),('倾角',TILT)]
    if pulse:
        legend += [('无外力对照',CONTROL),('外力',FORCE)]
    return plot_panel(t, rows, legend, pulse)


def plot_panel(t, rows, legend, pulse):
    image = Image.new('RGB', CANVAS, BG)
    draw = ImageDraw.Draw(image)
    x0, x1 = LEFT+77, CANVAS[0]-24
    y_top, y_bottom = 114, CANVAS[1]-47
    row_h = (y_bottom-y_top)/len(rows)
    xs = x0 + (x1-x0)*t/t[-1]
    panels = []
    ticks = np.arange(0, t[-1]+.001, 1 if pulse else 5)
    for index,(title, series, unilateral) in enumerate(rows):
        start = round(y_top+index*row_h)
        top, bottom = start+33, round(start+row_h)-10
        draw.text((LEFT+22,start-3), title, font=font(18), fill=FG)
        lo, hi = axis_limit([v for v,_ in series], unilateral)
        def convert(v):
            return bottom - (bottom-top)*(v-lo)/(hi-lo)
        if pulse:
            a0 = x0+(x1-x0)*pulse.start/t[-1]
            a1 = x0+(x1-x0)*(pulse.start+pulse.duration)/t[-1]
            draw.rectangle((a0,top,a1,bottom),fill='#f5dedb')
        for tick in ticks:
            x = x0+(x1-x0)*tick/t[-1]
            draw.line((x,top,x,bottom),fill='#e3e9e8')
        for yval in ([lo, (lo+hi)/2, hi] if unilateral else [lo,0.,hi]):
            y = convert(yval)
            draw.line((x0,y,x1,y),fill='#ced8d8')
            draw.text((x0-8,y),f'{yval:g}',font=font(13),anchor='rm',fill=MUTED)
        for values,color in series:
            ys = convert(values)
            points = list(zip(xs.tolist(),ys.tolist()))
            if color == COMMAND:
                # Step the command at the exact start of each control interval.
                points = [(x0,ys[0])]
                for idx in np.flatnonzero(np.diff(values)):
                    points.extend([(xs[idx],ys[idx]),(xs[idx],ys[idx+1])])
                points.append((x1,ys[-1]))
            draw.line(points, fill=color, width=2 if color != CONTROL else 1)
        panels.append((top,bottom))
    for tick in ticks:
        x = x0+(x1-x0)*tick/t[-1]
        draw.text((x,y_bottom+1),f'{tick:g}',font=font(14),anchor='mt',fill=MUTED)
    draw.text((x1,y_bottom+18),'试验时间 (s)',font=font(15),anchor='rt',fill=MUTED)
    lx = LEFT+22
    for label,color in legend:
        draw.line((lx,92,lx+21,92),fill=color,width=3)
        draw.text((lx+27,92),label,font=font(16),anchor='lm',fill=FG)
        lx += 42+draw.textlength(label,font=font(16))
    return image, xs, panels


def add_arrow(scene, anchor, world_force):
    geom = scene.geoms[scene.ngeom]
    mj.mjv_initGeom(geom, mj.mjtGeom.mjGEOM_ARROW, np.zeros(3), anchor,
                    np.eye(3).ravel(), np.array([.91,.12,.15,1], dtype=np.float32))
    unit = world_force / np.linalg.norm(world_force)
    mj.mjv_connector(geom, mj.mjtGeom.mjGEOM_ARROW, .019, anchor-.45*unit, anchor)
    scene.ngeom += 1


def render_movie(model, clips, label, suite, out, ffmpeg, mount_cm=0.):
    titles = {'forward_reverse':'前进与后退', 'maneuvers':'横移与转向', 'force_pulses':'外力扰动'}
    outpath = out/f'go2_{label}_mujoco_{suite}.mp4'
    data = mj.MjData(model)
    options = mj.MjvOption()
    options.geomgroup[3] = 0
    camera = mj.MjvCamera()
    camera.azimuth, camera.elevation = 112, -11
    with tempfile.TemporaryDirectory(dir=out) as temp:
        path = Path(temp)/'recording.mp4'
        argv = [ffmpeg, '-nostdin','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24',
                '-s',f'{CANVAS[0]}x{CANVAS[1]}','-r','25','-i','-','-an','-c:v','libx264','-threads','3',
                '-preset','veryfast','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(path)]
        with mj.Renderer(model,height=414,width=LEFT) as wide, mj.Renderer(model,height=224,width=LEFT) as close:
            with subprocess.Popen(argv,stdin=subprocess.PIPE) as proc:
                try:
                    for i,(run,pulse,free) in enumerate(clips):
                        plate, xs, panels = chart(run,pulse,free)
                        fixed = ImageDraw.Draw(plate)
                        fixed.rectangle((0,0,CANVAS[0],TOP-1),fill='#192f39')
                        fixed.text((18,8),f'Go2  /  {label}     {titles[suite]}',font=font(29),fill='white')
                        info = f'原生 MuJoCo   ·   1.50 m / 480 g   ·   安装点 x = {mount_cm:+g} cm   ·   50 Hz 策略'
                        fixed.text((20,48),info,font=font(14),fill='#c3d1d4')
                        if pulse:
                            point = '机身质心' if pulse.location == 'base' else '杆顶'
                            direction = ('前' if pulse.xy[0]>0 else '后') if pulse.xy[0] else ('左' if pulse.xy[1]>0 else '右')
                            detail = f'第 {i+1}/{len(clips)} 组    {point}向{direction}    {np.linalg.norm(pulse.xy):g} N × {pulse.duration:.2f} s'
                        else:
                            detail = '连续阶跃指令   ·   无外力'
                        fixed.text((LEFT+22,25),detail,font=font(21),fill='white')
                        for k in range(1,len(run['t']),2):
                            frame = plate.copy()
                            draw = ImageDraw.Draw(frame)
                            data.qpos[:] = run['qpos'][k]
                            mj.mj_forward(model,data)
                            f = run['force'][k]
                            active = np.any(f)
                            for renderer,distance,z,y in ((wide,2.9,.88,TOP),(close,.86,.20,TOP+414)):
                                camera.distance = distance
                                camera.lookat[:] = [data.qpos[0],data.qpos[1],z]
                                renderer.update_scene(data,camera=camera,scene_option=options)
                                if active:
                                    point = data.site('tip').xpos if pulse.location=='tip' else data.xipos[model.body('base').id]
                                    add_arrow(renderer.scene, point, f)
                                frame.paste(Image.fromarray(renderer.render()),(0,y))
                            t = run['t'][k]
                            draw.text((CANVAS[0]-19,24),f'{t:5.2f} s',font=font(22),anchor='rt',fill='white')
                            draw.text((17,TOP+642),'当前指令（机身航向坐标系）',font=font(17),fill=MUTED)
                            vx,vy,w = run['cmd'][k]
                            draw.text((17,TOP+674),f'vx  {vx:+.2f} m/s     vy  {vy:+.2f} m/s     ωz  {w:+.2f} rad/s',
                                      font=font(22),fill=FG)
                            if active:
                                draw.rounded_rectangle((15,TOP+12,126,TOP+45),radius=5,fill=FORCE)
                                draw.text((25,TOP+13),'正在施力',font=font(20),fill='white')
                            for top,bottom in panels:
                                draw.line((xs[k],top,xs[k],bottom),fill='#393d45',width=2)
                            proc.stdin.write(frame.tobytes())
                    proc.stdin.close()
                    if proc.wait():
                        raise RuntimeError('ffmpeg failed to encode the video')
                finally:
                    if proc.poll() is None:
                        proc.kill()
        os.replace(path,outpath)
    print(outpath,flush=True)
