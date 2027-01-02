"""Replay *the same* 32 Go2 world batches before and after generic fallback. No performance credit."""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch
import hashlib

from tools import rf_budget27 as b, rf_origin29 as origin, rf_drift29 as drift
from tools.rf_pool import read, sha, write, check
from robofidelity.direct02 import Direct

SOURCE = "9bea76007f5d"
STACKS = ("plain42", "rowcone40", "stock40", "rowcone40repeat", "plain42repeat")
FIELDS = ("q", "v", "warm", "u", "trace", "xy", "pos", "over")
ROOT = Path(__file__).resolve().parents[1]


def binding(path):
    fp = sha(path/"plan.json")
    check(fp == read(path/"registration.json")["plan"] == read(path/"lanes-complete.json")["plan"],
          "historical input")
    return fp


def jobs(root):
    ref = root.parent/"anchor30"
    plan = binding(ref)
    check(plan.startswith(SOURCE) and binding(root.parent/"route27")==b.ROUTE and
          plan == read(ROOT/"data/review30/anchor30.json")["plan"], "reference plan")
    for k in ("tools/rf_wide.py","tools/rf_budget27.py","robofidelity/checked26.py",
              "robofidelity/restore29.py","robofidelity/router27.py","robofidelity/relay26.py"):
        check(sha(ref/"repo"/k)==sha(ROOT/k),"source drift "+k)
    return design(plan)


def design(plan):
    jobs = dict(compile=dict(kind="kernel",cpu=True),
                record=dict(kind="record",needs=["compile"],reference=plan,
                            seeds=list(b.relay.IDS),actions=32,python="py42"))
    for name in STACKS:
        jobs[name] = dict(kind="replay",needs=["record"],mode=name,
                          python="py40" if "40" in name else "py42")
    jobs["report"] = dict(kind="compare",cpu=True,after=list(jobs))
    return jobs


def kernel(root, folder):
    r = b.kernel(root, folder)
    check(r["route"]=="seven-small" and r["binary"]==drift.receipt(root.parent/"anchor30","compile")["binary"],
          "numerical reference")
    return dict(**r, tariff=False, extra_training_seconds=0.)


@contextmanager
def simulator(root, folder, mode):
    import torch as t
    t.set_num_threads(1)
    check(mode in STACKS, "replay configuration")
    with ExitStack() as stack:
        if "40" in mode:
            if mode.startswith("rowcone"):
                stack.enter_context(origin.corrections("110"))
            stack.enter_context(drift.flags("40",2))
        with patch.object(b.budget, "Demand", Direct):
            pool = b.make(root,folder/"workers",dict(arm="priced"),b.relay.IDS,
                          route="seven-small",table=None)
        yield pool


def digest(tensors):
    h = hashlib.sha256()
    for a in tensors:
        h.update(str((str(a.dtype),tuple(a.shape))).encode())
        h.update(a.detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()


def selected(sim, ids):
    return {name:(getattr(sim,name).index_select(1,ids).transpose(0,1)
                   if name in ("trace","xy","pos") else getattr(sim,name).index_select(0,ids))
            for name in FIELDS}


def frame(sim, store, j):
    import torch as t
    req, flags, it, _ = sim.ledger[-1]
    ids = t.nonzero(flags != 0).flatten()
    ok = t.nonzero(flags == 0).flatten()
    saved = selected(sim, ids)
    for k,v in saved.items():
        store[f"{j}-{k}"] = v.cpu().numpy().copy()
    store[f"{j}-ids"] = ids.cpu().numpy().copy()
    return dict(tick=j, count=len(ids), fine=int((req[ids]==10).sum()),
                requests=digest([req]), mask=digest([flags]), accepted=digest(selected(sim,ok).values()),
                replay=digest(saved.values()), iterations=digest([it]))


def record(root,folder,j):
    import numpy as np
    data, outputs, stats = {}, {}, []
    ref = root.parent/"anchor30"
    check(binding(ref) == j["reference"],"reference")
    baseline = b.relay.tracefile(ref/"runs/signal",drift.receipt(ref,"signal"))
    with simulator(root, folder,"plain42") as p:
        s = p.sim
        original = s.step
        def capture(action,bias,down):
            i = len(stats)
            for k,v in dict(**s.carry(),sub=s.sub,action=action,bias=bias,down=down).items():
                data[f"{i}-{k}"] = v.detach().cpu().numpy().copy()
            original(action,bias,down)
            stats.append(frame(s,outputs,i))
        trace = {k:[] for k in baseline}
        costs = []
        with patch.object(s,"step",capture):
            b.relay.step(p,trace,costs,dict(rollout_s=0.,learn_s=0.,audit_s=0.))
        first = b.relay.mismatch({k:v[:1] for k,v in baseline.items()},trace)
        check(len(stats)==32 and sum(r["count"] for r in stats)==costs[0]["general"],"coverage")
        np.savez_compressed(folder/"inputs.npz",**data)
        np.savez_compressed(folder/"fallback.npz",**outputs)
        write(folder/"trace.json",dict(trajectory=trace,costs=costs))
    return dict(eligible=first is None, first=first, frames=stats, inputs=sha(folder/"inputs.npz"),
                output=sha(folder/"fallback.npz"), trace=sha(folder/"trace.json"),
                scope="Frozen mixed-solver inputs, not new training or delivery")


def replay(root,folder,j):
    import numpy as np
    import torch as t
    src = root/"runs/record/inputs.npz"
    old = drift.receipt(root,"record")
    check(sha(src)==old["inputs"],"raw inputs")
    stats, outputs = [], {}
    with simulator(root,folder,j["mode"]) as p, np.load(src,allow_pickle=False) as data:
        s = p.sim
        for i in range(32):
            def get(k):
                return t.from_numpy(data[f"{i}-{k}"]).to(p.device)
            for k,v in s.carry().items():
                v.copy_(get(k))
            s.sub.copy_(get("sub"))
            s.pre=s.sub.clone()
            s.step(get("action"),get("bias"),get("down"))
            stats.append(frame(s,outputs,i))
        p.sync()
    np.savez_compressed(folder/"fallback.npz",**outputs)
    return dict(eligible=True,frames=stats,output=sha(folder/"fallback.npz"),inputs=old["inputs"])


def compare(root,a,b):
    import numpy as np
    left,right = (drift.receipt(root,k) for k in (a,b))
    check(left["inputs"]==right["inputs"],"different inputs")
    paths = [root/"runs"/name/"fallback.npz" for name in (a,b)]
    check(all(sha(p)==v["output"] for p,v in zip(paths,(left,right),strict=True)), "output digest")
    first, different, changed = None, {}, set()
    same_request = same_mask = same_accepted = same_iterations = True
    total = comparable = 0
    by_tier = {"fine":[0,0],"coarse":[0,0]}
    with np.load(paths[0],allow_pickle=False) as x, np.load(paths[1],allow_pickle=False) as y, \
            np.load(root/"runs/record/inputs.npz",allow_pickle=False) as raw:
        for i,(r,q) in enumerate(zip(left["frames"],right["frames"],strict=True)):
            same_request &= r["requests"]==q["requests"]
            same_mask &= r["mask"]==q["mask"]
            same_accepted &= r["accepted"]==q["accepted"]
            same_iterations &= r["iterations"]==q["iterations"]
            total += r["count"]
            ids = x[f"{i}-ids"]
            if not np.array_equal(ids,y[f"{i}-ids"]) or r["mask"]!=q["mask"]:
                continue
            comparable += len(ids)
            diff = np.zeros(len(ids),dtype=bool)
            for k in FIELDS:
                l,m = x[f"{i}-{k}"],y[f"{i}-{k}"]
                check(l.shape==m.shape and l.dtype==m.dtype and len(l)==len(ids),"shape")
                if not len(ids):
                    continue
                neq = np.ascontiguousarray(l).view("u1")!=np.ascontiguousarray(m).view("u1")
                hit = neq.reshape(len(ids),-1).any(1)
                diff |= hit
                if not hit.any():
                    continue
                z = different.setdefault(k,dict(rows=0,abs_max=0.))
                z["rows"] += int(hit.sum())
                z["abs_max"] = max(z["abs_max"],float(np.abs(l.astype(float)-m.astype(float)).max()))
                if first is None:
                    index=int(ids[np.flatnonzero(hit)[0]])
                    first = dict(action=i+1,seed=b_seed(index),world=index%512,field=k)
            levels=raw[f"{i}-sub"][ids]
            for tier,n in (("fine",10),("coarse",2)):
                by_tier[tier][0] += int((levels==n).sum())
                by_tier[tier][1] += int(((levels==n)&diff).sum())
            changed.update(b_seed(int(i)) for i in ids[diff])
    return dict(inputs=left["inputs"],total=total,common=comparable,requests=same_request,
                mask=same_mask,accepted=same_accepted,iterations=same_iterations,first=first,
                changed_seeds=sorted(changed),different=different,by_tier=by_tier,
                exact=left["frames"]==right["frames"])


def b_seed(i):
    return b.relay.IDS[i//512]


def measure(root,folder,job):
    if job["kind"]=="kernel":
        return kernel(root,folder)
    if job["kind"]=="record":
        return record(root,folder,job)
    if job["kind"]=="replay":
        return replay(root,folder,job)
    check(job["kind"]=="compare","job")
    state={k:read(root/f"state/{k}.json")["state"] for k in job["after"]}
    tests={}
    for a,b_ in (("record","plain42"),("plain42","plain42repeat"),("rowcone40","rowcone40repeat"),
                 ("plain42","rowcone40"),("stock40","rowcone40"),("plain42","stock40")):
        if state[a]==state[b_]=="done":
            tests[a+"-"+b_]=compare(root,a,b_)
    ok=len(tests)==6 and all(z["exact"] for z in list(tests.values())[:3]) and all(
        z["requests"] and z["mask"] and z["accepted"] and z["common"]==z["total"] for z in tests.values())
    report=dict(eligible=ok,states=state,tests=tests,formal_speedup=None,
                note="Rows in by_tier are replay requests and changed requests. Same input for each action, not a closed loop.")
    write(folder/"comparison.json",report)
    return report
