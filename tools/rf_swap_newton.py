"""Equal-quota virtual Actor update audit for the fixed-step Newton panels.

One treatment and one low tolerance per call. Offset 16 is calibration only.
Offset 32/48/64 are scored separately with no refit. CPU only, no training.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from hashlib import sha256
import io
import json
import multiprocessing
import os
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from types import FunctionType

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"tools"), str(ROOT/"scripts"), str(ROOT/"studies/adaptive")]
from tools import rf_swap as old
from tools.rf_tolerance import require, sha

STEPS = 416
OFFSETS = (16, 32, 48, 64)
BLOCK = old.BLOCK
VIRTUAL = ROOT/"studies/adaptive/virtual_step.py"


def bind(fn, **kw):
    return FunctionType(fn.__code__, dict(fn.__globals__, **kw))


def frozen():
    """Run the unmodified historical initializer in an isolated working directory."""
    here, argv = Path.cwd(), sys.argv
    with TemporaryDirectory(prefix="rf-newton-step-") as tmp, redirect_stdout(io.StringIO()):
        try:
            os.chdir(tmp)
            sys.argv = [str(VIRTUAL), str(ROOT/"assets/panels")]
            return runpy.run_path(str(VIRTUAL))
        finally:
            os.chdir(here)
            sys.argv = argv


def panel(root, mode, low, offset, development=False):
    import numpy as np
    import torch as t
    from p08.v3_solver_test import digest
    stem = root/f"{mode}-{offset}"
    receipt = json.loads(stem.with_suffix(".json").read_bytes())
    require(receipt["mode"] == mode and receipt["offset"] == offset and
            receipt["steps_ms"] == [.2, 2, 20] and receipt["steps"] == STEPS and
            receipt["worlds"] == 16 and receipt["checkpoint_seed"] == 8011 and
            receipt["checkpoint_update"] == 512, "wrong panel")
    require(not receipt["warnings"] and not any(receipt["repeat_mismatches"].values()),
            "warnings or repeat mismatch")
    require(receipt["sha256"]["checkpoint"] == sha(ROOT/f"assets/go2/review2/{mode}.pt"),
            "unexpected weights")
    with np.load(stem.with_suffix(".npz"), allow_pickle=False) as archive:
        data = {k: archive[k] for k in archive.files}
    require(receipt["sha256"]["outputs"] == digest(data), "panel hash differs")
    require(data["ids"].tolist() == list(range(2*offset, 2*(offset+16), 2)), "wrong local IDs")
    levels = (low, "N8", "N12") if development else (low, "N8", "N12", "N10")
    for k in levels:
        require(not data[k+"term"].any(), "terminal in frozen block")
        require(receipt["tolerance_and_ls"][k] == [10.**-int(k[1:]), .01], "bad solver budget")
    keys = ["obs","raw","old","kin","stop","last_sign","prev_force","hist_min",
            "hist_mean","held","speed0","cue"]
    keys += [k+tag for k in levels for tag in ("td","lab","v","sw","lk","count")]
    z = {k: t.from_numpy(data[k]) for k in keys}
    require(z["old"].shape == (STEPS, 16), "bad sampling dimensions")
    return z, receipt["sha256"]["outputs"]


def step_fn(env, z, probe):
    import torch as t
    return bind(env["step"], o=z["obs"], raw=z["raw"], probe=probe,
                z={"old": t.cat((z["old"], z["old"]), dim=1)})


def worker(job):
    """Label four disjoint seats per anchor. No predictions or refitting here."""
    root, mode, low, offset = job
    import torch as t
    t.set_num_threads(1)
    dev = offset == 16
    split = "development" if dev else "held_out"
    env = frozen()
    z, digest = panel(root, mode, low, offset, development=dev)
    # The probe only feeds optional KL reporting; label generation uses dx.
    step = step_fn(env, z, z["obs"][0, :1])
    # The L/H/F/Q aliases are local arguments to the existing quota audit.
    names = {"L":low, "H":"N8", "F":"N12"}
    if not dev:
        names["Q"] = "N10"
    td = {k: z[v+"td"] for k,v in names.items()}
    lab = {k: z[v+"lab"] for k,v in names.items()}
    refs = {r:[step(i,td[r],lab[r])[1] for i in range(0, STEPS, BLOCK)]
            for r in names if r in ("F","Q")}
    norms = {names[r]:[float(v.norm()) for v in vv] for r,vv in refs.items()}
    require(min(min(row) for row in norms.values()) > 1e-10, "small reference step")
    swap = bind(old.evaluate_swaps, STEPS=STEPS, layouts=bind(old.layouts, STEPS=STEPS))
    gains, joint, baseline = swap(step,td,lab,refs,split)
    info = dict(offset=offset, panel_sha256=digest, reference_norms=norms,
                baseline_D_N12=baseline, swaps=len(gains),
                outcomes={names[r]:old.signs([d[r] for *_, d in gains]) for r in refs},
                opportunity={names[r]:rows for r,rows in joint.items()} if not dev else {})
    print("labeled", mode, low, offset, info["outcomes"], flush=True)
    return info, gains


def score(env, dev, z, low, target, gains):
    import numpy as np
    import torch as t
    from event_budget import priority
    from robofidelity.risk import features
    def select(scores):
        order = t.argsort(scores, dim=1, descending=True, stable=True)
        return t.zeros_like(scores, dtype=t.bool).scatter_(1, order[:, :4], True)
    def channels(panel):
        phase = ((31-t.arange(STEPS)%32).float()/31)[:, None, None].expand(-1, 16, -1)
        return t.cat((features(panel), phase), 2)
    def neighbours(source, query):
        key = source.flatten(0, 1).contiguous()
        return t.cat([t.argsort(t.cdist(b, key), dim=1, stable=True)[:, :32]
                      for b in query.flatten(0, 1).split(256)])
    def pred(idx, y):
        return y.flatten()[idx].mean(1).reshape(STEPS, 16)
    train, test = channels(dev), channels(z)
    full = neighbours(train, test)
    standard = neighbours(train[:, :, :-1], test[:, :, :-1])
    omit = lambda x: t.cat((x[:,:,:8], x[:,:,23:]), 2)
    no_history = neighbours(omit(train), omit(test))
    signed = pred(full, target)
    inputs = [z[k].tolist() for k in ("stop","held","last_sign")]
    inputs.append((z["hist_min"] >= env["TH"]).tolist())
    event = t.tensor([[priority(*x) for x in zip(*row,strict=True)] for row in zip(*inputs,strict=True)])
    td_prediction = pred(standard, (dev[low+"td"]-dev["N8td"]).abs())
    with t.no_grad():
        actor, ls = env["actor"], env["ls"]
        h = actor[:-1](z["obs"])
        trace = (((z["raw"]-actor(z["obs"]))/ls.exp().square()).unsqueeze(3)*
                 t.cat((h, t.ones_like(h[:,:,:1])), 2).unsqueeze(2)).flatten(2)
        for j in range(STEPS):
            if j%BLOCK:
                trace[j] += .99*.95*trace[j-1]
    masks = dict(signed=select(signed), no_boundary=select(pred(standard,target)),
                 no_history=select(pred(no_history,target)), unsigned=select(pred(full,target.abs())),
                 td=select(td_prediction), score=select(td_prediction*trace.norm(dim=2)),
                 velocity=select(pred(standard, (dev[low+"v"]-dev["N8v"]).norm(dim=2))),
                 event=select(event), exchange=select((event==2).float()),
                 low=t.zeros_like(signed,dtype=t.bool), high=t.ones_like(signed,dtype=t.bool))
    gen = t.Generator().manual_seed(228518)
    masks.update({f"rnd{i}":select(t.rand(STEPS,16,generator=gen)) for i in range(32)})
    diff = [float(signed[at,b]-signed[at,a]) for _,at,a,b,_ in gains]
    out = dict(direction={}, choices={}, reversals_N12_N10=sum(
        d["F"]*d["Q"] < 0 and min(abs(d["F"]),abs(d["Q"])) > old.TIE for *_,d in gains))
    for code,r in (("F","N12"),("Q","N10")):
        actual = [d[code] for *_,d in gains]
        pairs = [(a,b) for a,b in zip(actual,diff,strict=True) if min(abs(a),abs(b)) > old.TIE]
        out["direction"][r] = dict(informative=len(pairs), correct=sum(a*b>0 for a,b in pairs),
            predicted_positive=old.signs([v for v,p in zip(actual,diff,strict=True) if p > old.TIE]))
    # Only development observations form the fixed KL probe.
    step = step_fn(env, z, dev["obs"].flatten(0,1)[:1024])
    starts = range(0, STEPS, BLOCK)
    refs = {r:[step(i,z[r+"td"],z[r+"lab"]) for i in starts] for r in ("N12","N10")}
    counts = {k:z[k+"count"].to(t.int64).sum(2) for k in (low,"N8")}
    for name,mask in masks.items():
        require(name in ("low","high") or (mask.sum(1)==4).all(), "quota")
        td = t.where(mask,z["N8td"],z[low+"td"])
        lab = t.where(mask[...,None],z["N8lab"],z[low+"lab"])
        runs = [step(i,td,lab) for i in starts]
        row = out["choices"][name] = dict(
            mask_sha256=sha256(mask.numpy().tobytes()).hexdigest(),
            newton=int(t.where(mask,counts["N8"],counts[low]).sum()))
        for r in refs:
            values = []
            for a,b in zip(runs,refs[r],strict=True):
                absolute = float((a[1]-b[1]).norm())
                values.append([absolute**2/(float(b[1].square().sum())+old.EPS),
                               absolute, env["measure"](a,b)[3]])
            row[r] = values
            row[r+"_event_misses"] = {
                tag:int((t.where(mask,z["N8"+tag],z[low+tag])!=z[r+tag]).sum()) for tag in ("sw","lk")}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--mode", choices=("coupled","peak"), required=True)
    parser.add_argument("--low", choices=("N6","N4"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, choices=(1,2,3,4), default=3)
    args = parser.parse_args()
    require(__debug__ and not args.out.exists(), "need a new output filename and assertions enabled")
    os.environ.update(CUDA_VISIBLE_DEVICES="-1", CODEX_HOOK="0", PROBE_POLICY=args.mode,
                      OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      RF_FIXTURE_ROOT=str(ROOT/"assets/go2"))
    from assets import verify_installed
    for bundle in ("learning-panels.zip","go2-inputs.zip"):
        verify_installed(bundle)
    import torch as t
    import numpy as np
    t.set_num_threads(1)
    inputs = [(args.root.resolve(), args.mode, args.low, offset) for offset in OFFSETS]
    for job in inputs:
        panel(*job)
    with ProcessPoolExecutor(args.jobs,mp_context=multiprocessing.get_context("spawn")) as pool:
        labeled = list(pool.map(worker,inputs))
    env = frozen()
    info,gains = labeled[0]
    dev,digest = panel(*inputs[0],development=True)
    require(info["panel_sha256"]==digest, "calibration input changed")
    target = t.zeros((STEPS,16),dtype=t.float64)
    for _,at,a,b,d in gains:
        target[at,a] -= d["F"]/2
        target[at,b] += d["F"]/2
    result = dict(schema="rf.swap.newton.v1",mode=args.mode,low=args.low,high="N8",reference="N12",
                  sensitivity="N10",steps_ms=[.2,2,20],steps=STEPS,quota=4,worlds=16,block=BLOCK,
                  epsilon=old.EPS,tie=old.TIE,seeds=old.SEEDS,seed=8011,update=512,
                  torch=str(t.__version__),numpy=np.__version__,
                  sha256=dict(virtual=sha(VIRTUAL),swap=sha(Path(old.__file__)),script=sha(Path(__file__))),
                  metrics=["relative_squared_actor_step_error","absolute_actor_step_error","KL_ref_to_trial"],
                  opportunity_columns=["layout","block","baseline_D","best_N12_swap_gain",
                                       "positive_N12_count","sum_single_gains","joint_gain"],
                  development=info,held_out={})
    for job,(info,gains) in zip(inputs[1:],labeled[1:],strict=True):
        z,digest = panel(*job)
        require(info["panel_sha256"]==digest, "test input changed")
        info.update(score(env,dev,z,args.low,target,gains))
        result["held_out"][str(job[-1])] = info
        print("scored",args.mode,args.low,job[-1],info["direction"],flush=True)
    data = json.dumps(result,separators=(",",":"),allow_nan=False)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open("x",encoding="utf8",newline="\n") as f:
        f.write(data+"\n")


if __name__ == "__main__":
    main()
