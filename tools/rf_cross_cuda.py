"""Strictly a subproblem probe. Reference accelerations remain the fallback, never injected in training."""
import ctypes as C
import os
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.rf_pool import check,sha,write
from robofidelity.cross22 import model,keyframe,mj,t,np

N,R=48,256
FIELDS="size rows type limit M smooth J ref D loss tol out status iters".split()


class Batch(C.Structure):
    _fields_=[("count",C.c_int)]+[(name,C.c_void_p)for name in FIELDS]


def examples():
    result=[]
    for robot in ("g1","panda"):
        m=model(robot,2)
        d=mj.MjData(m)
        for s in range(4):
            mj.mj_resetDataKeyframe(m,d,m.key(keyframe(robot)).id)
            d.qvel[0]+=.01*(s-1)
            if robot=="panda":d.ctrl[7]=.003
            for j in range(13):
                if j:mj.mj_step(m,d,nstep=13)
                mj.mj_forward(m,d)
                check(not any(x.number for x in d.warning),"reference warning")
                n,r=m.nv,d.nefc
                check(n<=N and r<=R and max(d.efc_type,default=0)<=6,"use native fallback")
                a=np.empty((n,n))
                mj.mj_fullM(m,d,a)
                result.append(dict(robot=robot,size=n,rows=r,type=d.efc_type.copy(),M=a,
                    smooth=d.qacc_smooth.copy(),J=d.efc_J.reshape(r,n).copy(),ref=d.efc_aref.copy(),
                    D=d.efc_D.copy(),loss=d.efc_frictionloss.copy(),reference=d.qacc.copy()))
    return [result[i] for j in range(len(result)//2) for i in (j,j+len(result)//2)]


def residual(z,a):
    v=z["J"]@a-z["ref"]
    g=v*z["D"]
    g=np.where(z["type"]>=3,np.minimum(0.,g),np.where(z["type"]==0,g,np.clip(g,-z["loss"],z["loss"])))
    return float(np.max(np.abs(z["M"]@(a-z["smooth"])+z["J"].T@g)))


def packed(rows,count):
    buf={}
    for name,shape in zip(FIELDS, [(),(),(R,),(),(N,N),(N,),(R,N),(R,),(R,),(R,),(),(N,),(),()],strict=True):
        a=np.zeros((len(rows),*shape),np.int32 if name in ("type","size","rows","limit","status","iters") else np.float64)
        for i,z in enumerate(rows):
            if name not in z:continue
            val=z[name]
            a[(i,)+tuple(slice(0,n)for n in np.shape(val))]=val
        buf[name]=t.from_numpy(a).cuda()[t.arange(count,device="cuda")%len(rows)].contiguous()
    buf["limit"].fill_(50)
    buf["tol"].fill_(1e-7)
    return buf


def run(folder,path,timed):
    t.set_num_threads(1)
    lib=folder/"lib/contact.so"
    f=C.CDLL(str(lib)).rf_newton
    f.argtypes=[C.POINTER(Batch),C.c_void_p];f.restype=C.c_int
    rows=examples()
    def launch(b):
        batch=Batch(len(b["size"]),*(b[k].data_ptr()for k in FIELDS))
        rc=f(C.byref(batch),t.cuda.current_stream().cuda_stream)
        check(rc==0,f"launch {rc}")
    b=packed(rows,len(rows))
    launch(b)
    ref=[b[k].clone()for k in ("out","iters","status")]
    launch(b)
    repeat=all(t.equal(x,b[k]) for x,k in zip(ref,("out","iters","status"),strict=True))
    perm=t.argsort(b["size"],stable=True)
    group={k:v[perm].contiguous()for k,v in b.items()}
    launch(group)
    same=all(t.equal(x[perm],group[k]) for x,k in zip(ref,("out","iters","status"),strict=True))
    data={}
    for robot in ("g1","panda"):
        ids=[i for i,z in enumerate(rows)if z["robot"]==robot]
        metrics=[]
        for i in ids:
            z=rows[i]
            a=b["out"][i,:z["size"]].cpu().numpy()
            metrics.append([int(b["status"][i]),int(b["iters"][i]),z["rows"],residual(z,a),
                 residual(z,z["reference"]),float(np.max(np.abs(a-z["reference"])))])
        data[robot]=dict(nv=rows[ids[0]]["size"],samples=len(ids),fallback=sum(v[0]!=0 for v in metrics),
             max_residual=max(v[3]for v in metrics),max_native_residual=max(v[4]for v in metrics),
             max_qacc_difference=max(v[5]for v in metrics),median_qacc_difference=float(np.median([v[5]for v in metrics])),
             first_nonidentical=next((i for i,v in enumerate(metrics)if v[5]!=0),None),rows=metrics)
    b["type"][0,0]=7;b["size"][1]=N+1;b["rows"][2]=R+1;b["limit"][3]=0
    b["limit"][4]=1
    launch(b)
    rejected=b["status"][:5].tolist()
    guard=rejected[:4]==[2]*4 and rejected[4]==1
    passed=repeat and same and guard and all(x["fallback"]==0 and x["max_residual"]<1.01e-7 for x in data.values())
    times=[]
    if timed and passed:
        for size in (512,2048,4096):
            b=packed(rows,size)
            for i in range(14):
                t.cuda.synchronize()
                start=time.perf_counter()
                launch(b)
                t.cuda.synchronize()
                if i>=2:times.append([size,time.perf_counter()-start])
    write(path,dict(scope="Double precision isolated dense contact subproblem. No collision or PPO throughput claim.",
         source=sha(Path(__file__)),cuda=sha(ROOT/"robofidelity/contact22.cu"),binary=sha(lib),
         shape_groups_exact=same,repeat=repeat,guard=guard,invalid_status=rejected,passed=passed,robots=data,
         columns=["status","iterations","rows","residual_inf","native_residual_inf","qacc_abs_max"],
         timed=timed,seconds=times))
    print("verified",passed,rejected,{k:(v["fallback"],v["max_residual"],v["max_qacc_difference"])for k,v in data.items()},flush=True)


if __name__=="__main__":
    check(os.getenv("CODEX_HOOK")=="0" and __debug__,"isolation")
    run(Path(sys.argv[1]),Path(sys.argv[2]),"--timed" in sys.argv)
