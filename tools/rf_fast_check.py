"""Check and time the dedicated feet-on-plane Go2 step (robofidelity/go2_fast.h).

    CUDA_VISIBLE_DEVICES=-1 CODEX_HOOK=0 python -B tools/rf_fast_check.py cpu OUT.json --lib DIR      4.0.0 environment
        single steps from identical states and free rollouts against MuJoCo C, in double and single precision
    CODEX_HOOK=0 python -B tools/rf_fast_check.py gpu OUT.json --lib DIR --states OUT.npz              any environment with PyTorch and nvcc
        the CUDA build against the CPU build of the same source, then time per action for several widths, steps and mixes
cpu also writes OUT.npz, the walking states that gpu starts from.
"""
from __future__ import annotations

import argparse
import copy
import ctypes
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"tools"), str(ROOT/"scripts")]
import numpy as np

SCALE = np.array([.18, .32, .4]*4)
SOURCES = ("robofidelity/go2_fast.h", "robofidelity/go2_fast_fill.h", "robofidelity/go2_fast.cpp", "robofidelity/go2_fast.cu", "robofidelity/go2_fast.py")


def save(path, row):
    tmp = path.with_name(path.name+".partial")
    tmp.write_text(json.dumps(dict(row, sources={k: hashlib.sha256((ROOT/k).read_bytes()).hexdigest() for k in SOURCES}), indent=1, allow_nan=False)+"\n", encoding="utf8")
    tmp.replace(path)


def spread(e):
    e = np.asarray(e)
    return dict(median=float(np.median(e)), p99=float(np.percentile(e, 99)), max=float(e.max()), share_over_1e_4=float((e > 1e-4).mean()), steps=len(e))


def cpu(a):
    import mujoco as mj
    from studies.adaptive import collect as fx
    from robofidelity.go2_fast import Fast
    m, start = fx.fresh()
    double, single = Fast(m, a.lib), Fast(m, a.lib, single=True)
    lo, hi = m.actuator_ctrlrange.T
    feet, floor = [m.geom(k).id for k in ("FL", "FR", "RL", "RR")], m.geom("floor").id
    out, bank = dict(schema="rf.fast.cpu.v1", one_step={}, rollout={}), []
    for dt in (.2, .4, .5, 1., 2.):
        r, mm, n, sub = np.random.default_rng(0), copy.copy(m), 16, round(20/dt)
        mm.opt.timestep = dt/1000
        ds = [mj.MjData(mm) for _ in range(n)]
        for d in ds:
            d.qpos[:], d.qvel[:] = start[:19], start[19:]
        errors, other = ([], []), 0
        for _ in range(12):
            u, down = np.clip(start[7:19]+SCALE*np.tanh(.5*r.standard_normal((n, 12))), lo, hi), 4*r.random(n)
            for _ in range(sub):
                state = [np.array([getattr(d, k) for d in ds]) for k in ("qpos", "qvel", "qacc_warmstart")]
                got = [f.run(*state, u, down, dt/1000)[1] for f in (double, single)]
                for i, d in enumerate(ds):
                    d.ctrl[:], d.xfrc_applied[1, 2] = u[i], -down[i]
                    mj.mj_step(mm, d)
                ok = np.array([all(c.geom1 == floor and c.geom2 in feet for c in d.contact) for d in ds])
                other += int((~ok).sum())
                truth = np.array([d.qvel for d in ds])
                for e, g in zip(errors, got):
                    e += list(abs(g-truth).max(1)[ok])
            if dt == .2:
                bank += [(*[getattr(d, k).copy() for k in ("qpos", "qvel", "qacc_warmstart")], u[i], down[i]) for i, d in enumerate(ds)]
        out["one_step"][f"{dt:g}"] = dict(double=spread(errors[0]), single=spread(errors[1]), steps_with_other_contacts=other)
        # Free rollouts: the dedicated step never sees the engine's state again.
        for d in ds:
            mj.mj_resetData(mm, d)
            d.qpos[:], d.qvel[:] = start[:19], start[19:]
        a_, b_ = ([np.tile(start[:19], (n, 1)), np.tile(start[19:], (n, 1)), np.zeros((n, 18))] for _ in range(2))
        spent = [0., 0., 0.]
        for _ in range(20):
            u, z = np.clip(start[7:19]+SCALE*np.tanh(.35*r.standard_normal((n, 12))), lo, hi), np.zeros(n)
            t = [time.perf_counter()]
            for i, d in enumerate(ds):
                d.ctrl[:] = u[i]
                mj.mj_step(mm, d, nstep=sub)
            t.append(time.perf_counter())
            a_ = list(double.run(*a_, u, z, dt/1000, steps=sub)[:3])
            t.append(time.perf_counter())
            b_ = list(single.run(*b_, u, z, dt/1000, steps=sub)[:3])
            t.append(time.perf_counter())
            spent = [s+y-x for s, x, y in zip(spent, t, t[1:])]
        truth, steps = np.array([d.qpos for d in ds]), n*20*sub
        out["rollout"][f"{dt:g}"] = dict(actions=20, median_pose_gap=dict(double=float(np.median(abs(a_[0]-truth).max(1))), single=float(np.median(abs(b_[0]-truth).max(1)))),
                                         microseconds_per_step=dict(zip(("mujoco_c", "double", "single"), [1e6*s/steps for s in spent])))
        print(dt, out["one_step"][f"{dt:g}"]["double"], out["rollout"][f"{dt:g}"], flush=True)
    worst = max(v["double"]["max"] for v in out["one_step"].values())
    out["passed"] = worst < 1e-3 and all(v["median_pose_gap"]["double"] < 1e-3 for v in out["rollout"].values())
    np.savez_compressed(a.out.with_suffix(".npz"), **{k: np.array([b[i] for b in bank]) for i, k in enumerate(("q", "v", "warm", "ctrl", "down"))},
                        model=double.data, link=double.link)
    save(a.out, out)


def gpu(a):
    import torch as t
    with np.load(a.states) as z:
        z = {k: z[k] for k in z.files}
    a.lib.mkdir(parents=True, exist_ok=True)
    arch = "sm_%d%d" % t.cuda.get_device_capability(0)
    key = hashlib.sha256(b"".join((ROOT/k).read_bytes() for k in SOURCES)+arch.encode()).hexdigest()[:12]
    lib = a.lib/f"go2_fast_gpu-{key}.so"
    if not lib.exists():
        subprocess.run([a.nvcc, "-std=c++17", "-O3", f"-arch={arch}", "--shared", "-Xcompiler=-fPIC", "--cudart=shared", str(ROOT/"robofidelity/go2_fast.cu"), "-o", str(lib)], check=True)
    L = ctypes.CDLL(str(lib))
    L.go2_gpu_model.restype = ctypes.c_void_p
    code = ctypes.c_int()
    ptr = lambda x, k: x.ctypes.data_as(ctypes.POINTER(k))
    model = L.go2_gpu_model(ptr(z["model"], ctypes.c_double), ptr(z["link"], ctypes.c_int), len(z["link"]), ctypes.byref(code))
    if code.value:
        raise RuntimeError(f"CUDA {code.value}")
    from robofidelity.go2_fast import build
    host = build(a.lib)
    m, dev = len(z["q"]), "cuda"

    def fresh(n):
        k = np.arange(n) % m
        return {x: t.tensor(z[x][k], dtype=t.float32, device=dev) for x in ("q", "v", "warm", "ctrl", "down")}

    def launch(s, sub, n, room):
        r = L.go2_gpu_action(ctypes.c_void_p(model), n, a.iterations, ctypes.c_float(1e-8), ctypes.c_float(1e-3), *[ctypes.c_void_p(x.data_ptr()) for x in (
            sub, s["q"], s["v"], s["warm"], s["ctrl"], s["down"], *room)], ctypes.c_void_p(t.cuda.current_stream().cuda_stream))
        if r:
            raise RuntimeError(f"CUDA {r}")

    def room(n):
        f = lambda *k, d=t.float32: t.zeros(k, dtype=d, device=dev)
        return [f(10, n, 2), f(10, n, 2), f(10, n, 4), f(n), f(n, d=t.int32)]
    out = dict(schema="rf.fast.gpu.v1", card=t.cuda.get_device_name(0), arch=arch, against_cpu={}, ms_per_action={}, repeat={})
    for sub in (10, 5, 2, 1):
        n, s = m, fresh(m)
        count, force, clear = np.zeros(4, np.int64), np.zeros((n, 4)), np.zeros(n)
        q, v, w = (z[k].astype(np.float32).astype(float).copy() for k in ("q", "v", "warm"))
        c, d = z["ctrl"].astype(float), z["down"].astype(float)
        host.go2_many_f(ptr(z["model"], ctypes.c_double), ptr(z["link"], ctypes.c_int), len(z["link"]), ctypes.c_double(.002/sub), ctypes.c_double(1e-8), a.iterations,
                        n, 10*sub, *[ptr(x, ctypes.c_double) for x in (q, v, w, c, d, force, clear)], ptr(count, ctypes.c_long))
        keep = {k: x.clone() for k, x in s.items()}
        launch(s, t.full((n,), sub, dtype=t.int32, device=dev), n, room(n))
        t.cuda.synchronize()
        gap = abs(s["q"].cpu().numpy()-q).max(1)
        again = {k: x.clone() for k, x in keep.items()}
        launch(again, t.full((n,), sub, dtype=t.int32, device=dev), n, room(n))
        out["against_cpu"][str(sub)] = dict(spread(gap), what="pose after one action, GPU against CPU, both single precision")
        out["repeat"][str(sub)] = bool(t.equal(again["q"], s["q"]) and t.equal(again["v"], s["v"]))
    # Verify mixed step, iteration and tolerance requests against five homogeneous launches.
    # Include q/v, warmstart, every feedback sample, clearance and iteration count.
    n=4096
    controls=[(10,30,1e-8),(5,12,1e-8),(4,30,1e-8),(2,10,1e-6),(1,8,1e-8)]
    owner=(t.arange(n,device=dev)*17+3)%len(controls)
    def private(choices,broken=False):
        s,r=fresh(n),room(n)
        request=[t.tensor(column,dtype=tp,device=dev)[choices].contiguous()
                 for column,tp in zip(zip(*controls),(t.int32,t.int32,t.float32))]
        if broken:request[0][0]=0
        args=[*request,s["q"],s["v"],s["warm"],s["ctrl"],s["down"],*r]
        code=L.go2_private(ctypes.c_void_p(model),n,*[ctypes.c_void_p(x.data_ptr()) for x in args],
                          ctypes.c_void_p(t.cuda.current_stream().cuda_stream))
        if code:raise RuntimeError(f"private CUDA {code}")
        t.cuda.synchronize()
        return [s["q"],s["v"],s["warm"],r[0].transpose(0,1),r[1].transpose(0,1),r[2].transpose(0,1),r[3],r[4]]
    mixed=private(owner)
    def same(a,b):return t.equal(a.contiguous().view(t.uint8),b.contiguous().view(t.uint8))
    fields=["q","v","warm","velocity","position","force","clearance","newton"]
    mismatches=[]
    for i in range(len(controls)):
        ref=private(t.full_like(owner,i))
        ids=owner==i
        for key,x,y in zip(fields,mixed,ref,strict=True):
            if not same(x[ids],y[ids]):mismatches.append([i,key])
    again=private(owner)
    repeat=all(same(x,y) for x,y in zip(mixed,again,strict=True))
    invalid=private(owner,True)
    ok=all(bool(t.isfinite(v).all()) for v in mixed) and bool((mixed[-1]>=0).all()) and int(invalid[-1][0])==-1
    out["private"]=dict(worlds=n,controls=controls,mismatches=mismatches,repeat=repeat,finite_and_guarded=ok,
                        near_plane=int((mixed[-2]<=1e-3).sum()),fields=fields,
                        scope="Execution identity only. Collision fallback and control qualification remain separate.")
    for n in (() if a.probe_only else (4096, 16384, 32768)):
        mixes = {f"all-{k}": t.full((n,), k, dtype=t.int32, device=dev) for k in (10, 5, 2, 1)}
        mixed = t.full((n,), 1, dtype=t.int32, device=dev)
        mixed[::4] = 2
        mixes["quarter-2-rest-1"] = mixed
        mixed = t.full((n,), 2, dtype=t.int32, device=dev)
        mixed[::4] = 10
        mixes["quarter-10-rest-2"] = mixed
        for name, sub in mixes.items():
            s, r, times = fresh(n), room(n), []
            for k in range(24):
                t.cuda.synchronize()
                t0 = time.perf_counter()
                launch(s, sub, n, r)
                t.cuda.synchronize()
                times.append(1e3*(time.perf_counter()-t0))
                if k % 8 == 7:
                    s = fresh(n)
            out["ms_per_action"][f"{n}/{name}"] = float(np.median(times[4:]))
            print(n, name, round(out["ms_per_action"][f"{n}/{name}"], 3), "ms", flush=True)
    out["passed"] = all(v["median"] < 1e-3 and np.isfinite(v["max"]) for v in out["against_cpu"].values()) and all(out["repeat"].values())
    out["passed"]=out["passed"] and repeat and ok and not mismatches
    out["timed"]=not a.probe_only
    out["scope"]="Numerical pilot only. General contacts and full E12 are separate."
    save(a.out, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=("cpu", "gpu"))
    p.add_argument("out", type=Path)
    p.add_argument("--lib", type=Path, required=True)
    p.add_argument("--states", type=Path)
    p.add_argument("--probe-only", action="store_true", help="shared device, do not time")
    p.add_argument("--nvcc", default="nvcc")
    p.add_argument("--iterations", type=int, default=30)
    a = p.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    dict(cpu=cpu, gpu=gpu)[a.mode](a)
