"""Equal-count temporal budgets on the original Go2 CPU timestep panels.

32 decisions x 16 held worlds, either eight whole decisions or four worlds at
every decision. This script never rolls a policy forward or times a GPU.
"""
from __future__ import annotations
import argparse
from contextlib import redirect_stdout
from hashlib import sha256
import io
import json
import math
import os
from pathlib import Path
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory
import statistics as st

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"data/rf_temporal.json"
BLOCK, SEATS, T, W = 32,8,320,16
LEVELS = ("coupled","peak")


def stream(scores, threshold):
    """Irrevocable current decisions. Exhaust the quota at or before the last tick."""
    if not math.isfinite(threshold):
        raise ValueError("nonfinite threshold")
    remaining = SEATS
    for i,score in enumerate(scores):
        if i>=BLOCK or not math.isfinite(score):
            raise ValueError("bad score stream")
        forced = remaining == BLOCK-i
        take = remaining>0 and (forced or score>threshold or (score==threshold and i%4==0))
        remaining -= int(take)
        yield take,forced


def online(scores,threshold):
    if len(scores)!=BLOCK:
        raise ValueError("a full decision block is required")
    flags = list(stream(scores,threshold))
    assert sum(v for v,_ in flags)==SEATS
    return [i for i,(v,_) in enumerate(flags) if v],sum(f for _,f in flags)


def best(scores):
    return sorted(sorted(range(BLOCK),key=lambda i:(-scores[i],i))[:SEATS])


def signal(env):
    """Development predictions exclude the query world over its entire trajectory."""
    import torch as t
    from event_budget import priority
    z = env["z"]
    args = [z[k].tolist() for k in ("stop","held","last_sign")]
    args.append((z["hist_min"] >= env["TH"]).tolist())
    events = t.tensor([[priority(*a) for a in zip(*row,strict=True)] for row in zip(*args,strict=True)])
    x = env["X"]
    neighbours = []
    for j,chunk in enumerate(x.split(256)):
        distances = t.cdist(chunk,x)
        pos = t.arange(len(chunk))+j*256
        distances[(pos[:,None]%W)==(t.arange(len(x))[None,:]%W)] = t.inf
        neighbours.append(distances.topk(32,largest=False,sorted=True).indices)
    ids = t.cat(neighbours)
    result = {"event":(events[:,:W].float(),events[:,W:].float())}
    for key,y in (("td",(env["td"]["L"]-env["td"]["H"]).abs()),
                  ("velocity",(z["Lv"]-z["Hv"]).norm(dim=2))):
        calibration = y[:,:W].flatten()[ids].mean(1).reshape(T,W)
        result[key] = (calibration,env["pred"](y))
        if not t.equal(env["sel"](result[key][1]),env["masks"][key]):
            raise ValueError("old world mask mismatch")
    return result


def greedy(i,step,ref,err,lab):
    """Retest each possible next tick. Single-reference hindsight, no global optimum."""
    chosen = []
    low,y = err["L"].clone(),lab["L"].clone()
    trajectory = []
    for _ in range(SEATS):
        candidates = {}
        for j in range(BLOCK):
            if j in chosen:
                continue
            k = i+j
            low[k],y[k] = err["H"][k],lab["H"][k]
            dx = step(i,low,y)[1]
            candidates[j] = float((dx-ref).square().sum())
            low[k],y[k] = err["L"][k],lab["L"][k]
        new = min(candidates,key=lambda j:(candidates[j],j))
        chosen.append(new)
        low[i+new],y[i+new] = err["H"][i+new],lab["H"][i+new]
        trajectory.append(candidates[new])
    return chosen,trajectory


def replay(policy):
    import torch as t
    from assets import MANIFEST
    from replay import ADAPTIVE,compare
    sys.path[:0] = [str(ADAPTIVE),str(ROOT/"scripts"),str(ROOT)]
    sys.argv = ["virtual_step.py",str(ROOT/"assets/panels")]
    with redirect_stdout(io.StringIO()):
        env = runpy.run_path(str(ADAPTIVE/"virtual_step.py"))
    oldfile = Path(f"virtual_{policy}.json")
    compare(json.loads(oldfile.read_bytes()),json.loads((ADAPTIVE/oldfile).read_bytes()))
    z = env["z"]
    if env["mode"]!=policy or any(z[k+"term"].any() for k in env["td"]):
        raise ValueError("bad panel")
    err = {k:x[:,W:] for k,x in env["td"].items()}
    lab = {k:z[k+"lab"][:,W:] for k in err}
    step,measure = env["step"],env["measure"]
    refs = "HFQ" if policy=="coupled" else "HF"
    fields = signal(env)
    score = {k:pair[1].sum(1).tolist() for k,pair in fields.items()}
    threshold = {k:float(t.quantile(pair[0].sum(1),.75)) for k,pair in fields.items()}
    panel = "sensitivity_"+("sync" if policy=="coupled" else "check")+".npz"
    result = dict(panel=panel,thresholds=threshold,blocks=[],
                  panel_sha256=MANIFEST["bundles"]["learning-panels.zip"]["members"][panel][1],
                  checkpoint_sha256=sha256(env["ck"].read_bytes()).hexdigest())
    rnd = t.Generator().manual_seed(382611)
    random_order = t.rand((32,T//BLOCK,BLOCK),generator=rnd)
    for b,i in enumerate(range(0,T,BLOCK)):
        print(policy,"block",b,flush=True,file=sys.stderr)
        sl = slice(i,i+BLOCK)
        reference = {r:step(i,err[r],lab[r]) for r in refs}
        if min(float(x[1].norm()) for x in reference.values())<=1e-10:
            raise ValueError("near-zero reference")
        entry = dict(block=b,forced={},greedy_order={},greedy_squared_absolute={},choices={})
        result["blocks"].append(entry)
        whole = {f"cycle_{j}":list(range(j,BLOCK,4)) for j in range(4)}
        world = {k:env["sel"](pair[1])[sl] for k,pair in fields.items()}
        for key,values in score.items():
            whole["online_"+key],entry["forced"][key] = online(values[sl],threshold[key])
            whole["future_"+key] = best(values[sl])
        for j in range(32):
            whole["rnd"+str(j)] = best(random_order[j,b].tolist())
            world["rnd"+str(j)] = env["masks"]["rnd"+str(j)][sl]
        world["score"] = env["masks"]["score"][sl]
        world["cycle"] = (t.arange(BLOCK)[:,None]+t.arange(W)[None,:])%4==0
        difference = z["Lsw"][sl,W:] != z["Hsw"][sl,W:]
        entry["swap_disagreement_times"] = int(difference.any(1).sum())
        entry["swap_disagreements"] = int(difference.sum())
        for r,ref in reference.items():
            order,path = greedy(i,step,ref[1],err,lab)
            entry["greedy_order"][r] = order
            entry["greedy_squared_absolute"][r] = path
            whole["oracle_"+r] = sorted(order)
        all_masks = {"low":t.zeros((BLOCK,W),dtype=t.bool),"high":t.ones((BLOCK,W),dtype=t.bool)}
        for name,ticks in whole.items():
            mask = t.zeros((BLOCK,W),dtype=t.bool)
            mask[ticks,:] = True
            assert int(mask.sum())==128 and len(ticks)==8
            all_masks["time_"+name] = mask
        for name,mask in world.items():
            assert (mask.sum(1)==4).all()
            all_masks["world_"+name] = mask
        for name,mask in all_masks.items():
            mix,y = err["L"].clone(),lab["L"].clone()
            mix[sl] = t.where(mask,err["H"][sl],err["L"][sl])
            y[sl] = t.where(mask[...,None],lab["H"][sl],lab["L"][sl])
            trial = step(i,mix,y)
            actual = t.where(mask,z["Hsw"][sl,W:],z["Lsw"][sl,W:])
            rec = entry["choices"][name] = dict(
                mask=whole[name[5:]] if name.startswith("time_") else sha256(mask.numpy().tobytes()).hexdigest())
            for r,ref in reference.items():
                _,rel,_,kl = measure(trial,ref)
                absolute = float((trial[1]-ref[1]).norm())
                rec[r] = [rel,absolute,kl,int((actual!=z[r+"sw"][sl,W:]).sum())]
                if name=="time_oracle_"+r:
                    assert math.isclose(absolute**2,entry["greedy_squared_absolute"][r][-1],rel_tol=1e-10)
                if name.startswith("world_") and name[6:] in ("td","score","velocity") and r in env["blocks"][b]:
                    compare(rel,env["blocks"][b][r][name[6:]][1])
    return result


def aggregate(rows):
    def column(name,r,index):
        if name.endswith("_random"):
            prefix = name[:-6]
            return [st.median(b["choices"][prefix+"rnd"+str(j)][r][index] for j in range(32)) for b in rows]
        return [b["choices"][name][r][index] for b in rows]
    names = [k for k in rows[0]["choices"] if "_rnd" not in k]+["world_random","time_random"]
    out = {}
    for r in rows[0]["greedy_order"]:
        group = out[r] = {}
        for name in names:
            rel = column(name,r,0)
            group[name] = dict(median_rel=st.median(rel),worst_rel=max(rel),mean_squared=st.fmean(x*x for x in rel),
                median_abs=st.median(column(name,r,1)),median_kl=st.median(column(name,r,2)),
                swap_differences=sum(column(name,r,3)),
                wins_against_world_td=sum(x<y for x,y in zip(rel,column("world_td",r,0))),
                wins_against_time_random=sum(x<y for x,y in zip(rel,column("time_random",r,0))))
    return out


def main():
    from assets import verify_installed
    from replay import compare
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--save",action="store_true")
    mode.add_argument("--check",action="store_true")
    args = cli.parse_args()
    if not __debug__ or os.name!="posix":
        raise RuntimeError("use Linux/WSL without -O")
    for bundle in ("go2-inputs.zip","learning-panels.zip"):
        verify_installed(bundle)
    report = dict(schema="rf.temporal.v1",seed=8011,update=512,step_ms=dict(L=.4,H=.2,F=.1,Q=.05),
                  steps=T,worlds=W,block=BLOCK,fine_ticks=SEATS,fine_positions=128,
                  time_random_seed=382611,world_random_seed=228518,
                  metrics=["relative_actor_displacement","absolute_actor_displacement","KL_ref_trial","swap_disagreements"],
                  scope="One virtual Adam step on fixed H histories; time_future and time_oracle are noncausal.")
    for policy in LEVELS:
        env = dict(os.environ,PROBE_POLICY=policy,CUDA_VISIBLE_DEVICES="-1",CODEX_HOOK="0",OMP_NUM_THREADS="1",
                   MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",RF_FIXTURE_ROOT=str(ROOT/"assets/go2"))
        with TemporaryDirectory(prefix="rf-temporal-") as tmp:
            data = subprocess.check_output([sys.executable,"-B",str(Path(__file__).resolve()),"--child"],
                                           cwd=tmp,env=env)
        report[policy] = json.loads(data)
        report[policy]["summary"] = aggregate(report[policy]["blocks"])
    if args.save:
        with OUT.open("x",encoding="utf8",newline="\n") as f:
            json.dump(report,f,allow_nan=False,separators=(",",":"))
            f.write("\n")
    if args.check:
        compare(report,json.loads(OUT.read_bytes()))
    for p in LEVELS:
        for r,row in report[p]["summary"].items():
            print(p,r,{k:round(x["median_rel"]*100,4) for k,x in row.items()})


if __name__=="__main__":
    if sys.argv[1:]==["--child"]:
        p = os.environ["PROBE_POLICY"]
        if p not in LEVELS or os.getenv("CUDA_VISIBLE_DEVICES")!="-1":
            raise ValueError("expected CPU panel")
        print(json.dumps(replay(p),allow_nan=False))
    else:
        main()
