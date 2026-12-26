"""Render recorded 1 ms hand-judge states. Does not resimulate, train or alter a verdict."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image,ImageDraw,ImageFont

CASES=(("hold-2681001-2",2,"Hold under load","A late drop"),
       ("spin-2681007-2",0,"Rotation about z","Largest supported turn"),
       ("reorient-2681006-5",26,"3D orientation","Closest retained approach"))


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def render_model(data,assets,folder):
    import mujoco as mj
    manifest=json.loads((data/"manifest.json").read_bytes())
    for k,r in manifest["files"].items():
        assert sha(data/k)==r["local"]
    source=assets/"leap_rh_mjx.xml"
    assert sha(source)==manifest["files"][source.name]["source"]
    rig=ET.parse(source)
    inventory=json.loads((data/"visual.json").read_bytes())["files"]
    for mesh in rig.findall(".//mesh"):
        file=assets/Path(mesh.get("file")).name
        b=file.read_bytes()
        assert hashlib.sha1(b"blob %d\0"%len(b)+b).hexdigest()==inventory[file.name]["git"]
        mesh.set("file",str(file.resolve()))
    rig.write(folder/source.name,encoding="utf-8")
    scene=ET.parse(data/"scene_mjx_cube.xml")
    scene.write(folder/"scene_mjx_cube.xml",encoding="utf-8")
    cube=ET.parse(data/"reorientation_cube.xml")
    body=cube.find(".//body[@name='cube']")
    # Six inset face markers are attached to the recorded free body. Physics remains disabled.
    shades=("0.95 0.30 0.065","0.06 0.55 0.69","0.97 0.64 0.08",
            "0.14 0.33 0.71","0.94 0.94 0.85","0.055 0.64 0.42")
    for side in range(6):
        normal=side//2
        pos=np.zeros(3)
        pos[normal]=.035*(1 if side%2==0 else -1)
        size=np.full(3,.0305)
        size[normal]=.00035
        vec=lambda x:" ".join(str(v) for v in x)
        ET.SubElement(body,"geom",type="box",pos=vec(pos),size=vec(size),contype="0",conaffinity="0",
                      mass="0",group="2",rgba=shades[side]+" 1")
    cube.write(folder/"reorientation_cube.xml",encoding="utf-8")
    m=mj.MjModel.from_xml_path(str(folder/"scene_mjx_cube.xml"))
    original=mj.MjModel.from_xml_path(str(data/"scene_mjx_cube.xml"))
    for name in ("nq","nv","nu","nbody"):
        assert getattr(m,name)==getattr(original,name)
    assert all(m.joint(i).name==original.joint(i).name for i in range(m.njnt))
    m.vis.global_.offwidth=800
    m.vis.global_.offheight=576
    m.vis.quality.offsamples=4
    m.vis.quality.shadowsize=1024
    m.vis.headlight.ambient[:]=[.29,.32,.36]
    m.vis.headlight.diffuse[:]=[.49,.53,.57]
    m.vis.headlight.specular[:]=[.08,.08,.08]
    m.light_diffuse[:]*=.58
    m.light_specular[:]*=.45
    for k in range(m.ngeom):
        name=m.body(m.geom_bodyid[k]).name
        if name in ("world","goal"):
            m.geom_rgba[k,3]=0
            m.geom_matid[k]=-1
        if name=="cube" and m.geom(k).name=="cube":
            m.geom_group[k]=2
            m.geom_rgba[k]=[.09,.12,.17,1]
        if name not in ("world","goal","cube") and m.geom_group[k]==2:
            m.geom_matid[k]=-1
            m.geom_rgba[k]=([.74,.80,.87,1] if name.endswith(("_px","_ds","_md")) else
                            [.38,.48,.62,1] if name.endswith("_bs") else [.27,.35,.47,1])
    return m


def case_data(root,key,case):
    row=json.loads((root/"receipts"/(key+".json")).read_bytes())
    fp=root/"runs"/key/"trace.npz"
    assert sha(fp)==row["trace"]
    with np.load(fp,allow_pickle=False) as z:
        s=z["states"][:,case].astype(np.float64)
    assert s.shape==(100,67)
    score=row["saved"]["512"]["score"]
    p=score["per_case"]
    alive=(s[:,64]==0)
    active=(s[:,63]>0)&alive&(np.arange(100)>=6)
    yaw=np.cumsum(s[:,66]*active)
    assert abs(yaw[-1]-p["support_yaw"][case])<3e-5
    assert bool((~alive).any())==p["drop"][case]
    z=next((i for i,o in enumerate(alive) if not o),99)
    tip=s[:,62].astype(int)
    switches=np.cumsum((tip!=np.r_[0,tip[:-1]])&active)
    assert int(switches[-1])==p["tip_changes"][case]
    dist=np.linalg.norm(s[:,16:19]-np.array([.11,0.,.03]),axis=1)*1000
    note=dict(key=key,case=case,step=512,trace=row["trace"],actor=row["saved"]["512"]["actor"],
              judge_ms=score["judge_ms"],scenario=score["scenario"],supported_yaw_rad=float(yaw[-1]),
              drop_tick=int(z+1) if not alive[z] else None,contact_changes=int(switches[-1]),
              best_angle=float(s[6:z+1,65].min()) if key.startswith("reorient") else None,
              pass_rule=bool(p["qualified"][case]),goals=p["goals"][case])
    return s,tip,switches,yaw,dist,alive,z,note


def frames(m,viewer,root):
    import mujoco as mj
    fontdir=Path("/usr/share/fonts/truetype/dejavu")
    font=lambda face,n:ImageFont.truetype(str(fontdir/(face+".ttf")),n)
    mono,small,mid,title,value=(font("DejaVuSansMono",18),font("DejaVuSans",18),font("DejaVuSans-Bold",21),
                              font("DejaVuSans-Bold",34),font("DejaVuSans-Bold",33))
    cam=mj.MjvCamera()
    cam.lookat[:]=[.084,0,.019]
    cam.azimuth=123
    cam.elevation=-55
    cam.distance=.359
    opt=mj.MjvOption()
    opt.geomgroup[:]=0
    opt.geomgroup[2]=1
    opt.sitegroup[:]=0
    d=mj.MjData(m)
    cyan="#6fe2d2"
    light="#e8f0f7"
    muted="#acbfd2"
    amber="#ffc36c"
    for idx,(key,case,label,kind) in enumerate(CASES):
        s,tips,changes,yaw,dist,alive,end,note=case_data(root,key,case)
        print(json.dumps(note),flush=True)
        mj.mj_resetDataKeyframe(m,d,m.key("home").id)
        if idx==0:
            curve,top,bottom,unit=dist,160.,0.,"Offset from grasp site  /  mm"
        elif idx==1:
            curve,top,bottom,unit=yaw*180/np.pi,190.,-20.,"Supported rotation  /  deg"
        else:
            curve,top,bottom,unit=s[:,65]*180/np.pi,180.,0.,"Target error  /  deg"
        for j in range(len(s)):
            i=min(j,end)
            d.qpos[:]=s[i,:23]
            d.qvel[:]=s[i,23:45]
            mj.mj_forward(m,d)
            viewer.update_scene(d,camera=cam,scene_option=opt)
            arr=viewer.render()
            # Map the renderer's black clear colour to a neutral dark background.
            arr=np.maximum(arr,np.array([7,14,23],dtype=np.uint8))
            canvas=Image.new("RGB",(1280,720),"#101a28")
            canvas.paste(Image.fromarray(arr),(0,88))
            draw=ImageDraw.Draw(canvas)
            def text(x,y,msg,style=small,color=light):
                draw.text((x,y),msg,font=style,fill=color)
            text(32,12,"ROBOFIDELITY   /   LEAP HAND   /   NATIVE EVALUATION",mono,cyan)
            text(30,38,label,title)
            text(821,18,f"0{idx+1} / 03    SELECTED CASE",mono,muted)
            text(820,46,kind,mid)
            draw.line((800,88,800,664),fill="#304863",width=2)
            text(834,108,f"TRAIN  {key.split('-')[-1]} ms    TEST  1 ms",mono,muted)
            text(834,141,f"Seed {key.split('-')[1]}   ·   case {case:02d}",small,muted)
            text(834,193,unit,mid)
            text(834,227,f"{curve[i]:.1f}",value,cyan if alive[i] else amber)
            x0,y0,x1,y1=835,291,1234,423
            for f in (0.,.5,1.):
                y=int(y1-(y1-y0)*f)
                draw.line((x0,y,x1,y),fill="#33485c")
            def point(q):
                return (x0+round((x1-x0)*q/99),round(y1-(y1-y0)*np.clip((curve[q]-bottom)/(top-bottom),0,1)))
            if idx:
                threshold=180. if idx==1 else .20*180/np.pi
                y=round(y1-(y1-y0)*(threshold-bottom)/(top-bottom))
                for x in range(x0,x1,12):
                    draw.line((x,y,x+5,y),fill=amber,width=2)
                text(660,635,"180 deg" if idx==1 else "11.5 deg",mono,amber)
                text(512,635,"Target",mono,muted)
            if i>0:
                draw.line([point(q) for q in range(i+1)],fill=cyan,width=3)
            x,y=point(i)
            draw.ellipse((x-5,y-5,x+5,y+5),fill=light)
            text(x0,431,"0 s",mono,muted)
            text(x1-35,431,"5 s",mono,muted)
            text(835,478,"Fingertip contact",mid)
            for g,letter in enumerate(("Index","Middle","Ring","Thumb")):
                x=835+g*100
                draw.rounded_rectangle((x,520,x+89,553),radius=5,fill=cyan if tips[i]&(1<<g) else "#263d53")
                text(x+9,524,letter,small,"#101a28" if tips[i]&(1<<g) else muted)
            text(835,575,f"Contact-set changes    {changes[i]:2d}",mono,muted)
            status="SETTLING" if i<6 else "DROPPED / HELD FRAME" if not alive[i] else "IN CONTACT" if s[i,63] else "NO CONTACT"
            text(835,616,f"{.05*(i+1):.2f} s   {status}",mono,cyan if alive[i] else amber)
            text(30,680,"Recorded poses   /   20 Hz   /   PPO update 512",mono,muted)
            text(829,680,"Case passed" if note["pass_rule"] else "Case did not pass",mid,cyan if note["pass_rule"] else amber)
            yield canvas


def main():
    import mujoco as mj
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("data","assets","root","dest"):
        parser.add_argument(key,type=Path)
    a=parser.parse_args()
    check=a.dest.resolve()
    check.mkdir(parents=True,exist_ok=False)
    m=render_model(a.data,a.assets,check)
    cmd=["ffmpeg","-nostdin","-loglevel","error","-f","rawvideo","-pix_fmt","rgb24","-s","1280x720",
         "-r","20","-i","pipe:0","-an","-c:v","libx264","-threads","2","-crf","18","-pix_fmt","yuv420p",
         "-movflags","+faststart",str(check/"hand26.mp4")]
    with mj.Renderer(m,height=576,width=800) as viewer,subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
        for i,frame in enumerate(frames(m,viewer,a.root)):
            if i in (45,148,235):
                frame.save(check/f"sample-{i}.png")
            proc.stdin.write(frame.tobytes())
        proc.stdin.close()
        assert i==299 and proc.wait()==0
    print(sha(check/"hand26.mp4"))


if __name__=="__main__":
    assert __debug__ and os.environ.get("MUJOCO_GL")=="osmesa"
    main()
