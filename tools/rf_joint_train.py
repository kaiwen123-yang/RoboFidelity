"""Time-matched Go2 clocks. Reuse the registered PPO, feedback and reset path."""
from collections import Counter
from contextlib import ExitStack
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import sys
import textwrap
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"scripts")]
from robofidelity import clock20, tail20
from tools import rf_speed_train as job, rf_behavior_audit as audit
from tools.rf_world_state import check, load, save, digest
import torch as t

CLOCKS = {"clock":clock20.PublicClock, "gray":clock20.GrayClock}


def decision():
    class Decide(job.Decision):
        def __init__(self,args,unused):
            super().__init__(args,unused)
            self.clock = CLOCKS[self.arm](self.width) if self.arm in CLOCKS else None

        def finish(self,update):
            r = super().finish(update)
            if self.clock:
                check(self.clock.tick == update*32, "clock reset")
                r.update(tick=self.clock.tick, debt=list(self.clock.debt), forced=list(self.clock.forced))
            return r

    src = textwrap.dedent(inspect.getsource(job.Decision.choose))
    check(src.count('("protected","offset")')==2 and src.count("    self.traces.append")==1,
          "unexpected decision implementation")
    src = src.replace('("protected","offset")','("protected","offset","clock","gray")')
    src = src.replace("    self.traces.append",
                      "    if self.clock is not None: fine=self.clock.step(votes)\n    self.traces.append")
    ns = dict(vars(job))
    exec(compile(src,"<public-clock-v1>","exec"),ns)
    Decide.choose = ns["choose"]
    return Decide


def plant():
    """Restrict grouping to two static sets of four, retaining the same actions and votes."""
    class Groups(job.MultiRate):
        pass
    src = textwrap.dedent(inspect.getsource(job.MultiRate.execute))
    a = src.index("    if all(choices)")
    b = src.index("        ids=t.cat", a)
    src = src[:a] + """    check(len(choices)==8, "group width")
    self.split_calls+=1
    out=[]
    for start,flag in ((0,True),(0,False),(4,True),(4,False)):
        indices=[j for j in range(start,start+4) if choices[j]==flag]
        if not indices:continue
""" + src[b:]
    ns = dict(vars(job))
    exec(compile(src,"<four-lane-reference>","exec"),ns)
    Groups.execute = ns["execute"]
    return Groups


def audit_run(root,name,spec):
    base = root/"run"/name
    result = load(root/"results"/(name+".json"))
    meta = load(base/"run.json")
    end = load(base/"complete.json")
    steps = spec["updates"]
    seeds = spec["seeds"]
    check(result["mode"] == meta["method"] == spec["arm"] and result["seeds"] == seeds
          and meta["seeds"] == seeds and result["variant"] == spec["variant"]
          and result["updates"] == steps and result["proof"] == digest(base/"complete.json")
          and digest(base/"blocks.jsonl") == end["blocks"] and digest(base/"run.json")==end["run"],
          "run identity")
    rows = [json.loads(row) for row in (base/"blocks.jsonl").read_bytes().splitlines()]
    check(len(rows)==steps, "training length")
    clock = CLOCKS[spec["arm"]](len(seeds)) if spec["arm"] in CLOCKS else None
    high = [0]*len(seeds)
    mask = bytearray()
    mixed = calls = 0
    for u,row in enumerate(rows,1):
        check(row["update"]==u and len(row["choices"])==32 and result["choices"][u-1]==row["choices"], "rows")
        for j,(votes,choices) in enumerate(row["choices"]):
            if clock:
                check(clock.step(votes)==choices, "clock reconstruction")
            elif spec["arm"]=="protected":
                check([k>=8+16*((13*j)%32) for k in votes]==choices,"strata")
            else:
                check([spec["arm"]=="fine" or (spec["arm"]=="period" and j%4==0)]*len(seeds)==choices,"fixed")
            mask.extend(choices)
            mixed += int(len(set(choices))>1)
            g = spec["group"]
            calls += sum(len(set(choices[i:i+g])) for i in range(0,len(seeds),g))
            high = [x+y for x,y in zip(high,choices,strict=True)]
        if clock:
            check(row["tick"]==clock.tick and row["debt"]==clock.debt and row["forced"]==clock.forced,"state")
        check(row["per_seed"]=={str(s):25600*(32*u+h) for s,h in zip(seeds,high)}
              and sum(row["per_seed"].values())==row["physical_steps"],"work mismatch")
    check(mask==(base/"masks.bin").read_bytes() and result["masks"]==digest(base/"masks.bin"), "mask")
    checkpoints = sorted({1,steps,*range(64,steps+1,64)})
    learners = {}
    for s in map(str,seeds):
        folder = base/s
        start = load(folder/"start.json")
        logs = [json.loads(r) for r in (folder/"progress.jsonl").read_bytes().splitlines()]
        check(end["logs"][s]==digest(folder/"progress.jsonl") and len(logs)==steps, "log")
        sums = Counter()
        snaps = {}
        for u,(a,b) in enumerate(zip(logs, rows, strict=True),1):
            sums.update(a["counts"])
            check((a["update"],a["optimizer_steps"],a["policy_decisions"],a["feedback_steps"],a["physics_steps"])
                  == (u,32*u,16384*u,163840*u,b["per_seed"][s]) and a["counts"]==b["counts"][s]
                  and dict(sums)==a["totals"] and all(math.isfinite(a[k]) for k in audit.FIELDS), "training")
            if u not in checkpoints:
                continue
            key = digest(folder/f"update-{u:06d}.pt")
            check(key==b["checkpoint"][s]==a["checkpoint"]["sha256"],"checkpoint hash")
            cp = audit.checkpoint(folder,u)
            check(cp["seed"]==int(s) and cp["update"]==u and cp["protocol"]==start["protocol"]
                  and cp["protocol"]["method"]==spec["arm"] and cp["protocol"]["updates"]==steps
                  and cp["initial_sha256"]==start["initial_sha256"] and cp["schedule_sha256"]==start["schedule_sha256"],
                  "checkpoint provenance")
            state = cp["optimizer"]["state"]
            check(len(state)==17 and all(int(p["step"])==32*u for p in state.values()),"Adam")
            h = hashlib.sha256()
            for k,w in sorted(cp["actor"].items()):
                check(bool(t.isfinite(w).all()), "nonfinite actor")
                h.update(k.encode()); h.update(w.contiguous().numpy().tobytes())
            snaps[str(u)] = dict(actor=h.hexdigest(),checkpoint=key)
        check(snaps[str(steps)]["actor"]==end["actors"][s]==result["actors"][s],"final actor")
        learners[s] = dict(init=audit.ident(folder), counts=dict(sums), checkpoints=snaps)
    return dict(schema="rf.joint20.record.1",method=spec["arm"],seeds=seeds,spec=spec,learners=learners,
                mixed=mixed, grouped_calls=calls, substeps=result["substeps"], fine_pct=result["fine_pct"],
                forced=clock.forced if clock else None, loop_s=sum(result["clock_s"]),
                internal_s=end["internal_s"],resets=end["resets"], masks=result["masks"],
                trial=digest(root/"results"/(name+".json")), code=digest(__file__), backend=meta["source"])


def worker(root,name,spec):
    check(spec["group"] in (4,8) and spec["arm"] in ("fine","period","protected",*CLOCKS), "mode")
    check(len(set(spec["seeds"]))==len(spec["seeds"]) in (1,8), "width")
    with ExitStack() as patches:
        patches.enter_context(patch.object(job,"Decision",decision()))
        patches.enter_context(patch.object(job,"MODES",(*job.MODES,*CLOCKS)))
        patches.enter_context(patch.object(job,"speed_solver",tail20))
        patches.enter_context(patch.object(job,"SEEDS",spec["seeds"]))
        if spec["group"]==4:
            patches.enter_context(patch.object(job,"MultiRate",plant()))
        job.trial(root,name,spec["arm"],len(spec["seeds"]),spec["updates"],spec["variant"])
    save(root/"records"/(name+".json"), audit_run(root,name,spec))


def evaluate(root,name,step):
    from tools import rf_behavior_eval as score
    ev = score.evaluator
    record = load(root/"records"/(name+".json"))
    folder = root/"run"/name
    dest = root/"scores"/f"{name}-{step}.json"
    check(digest(ev.__file__)==score.PIN and step in audit.POINTS and record["spec"]["updates"]==512
          and len(record["seeds"])==8 and not dest.exists(), "independent evaluation")
    def loader(base,method,u):
        check((base,method,u)==(folder,record["method"],step), "evaluation binding")
        return score.policies(folder,record,step)
    with patch.object(ev,"inputs",loader):
        ev.evaluate(folder,record["method"],step,dest,Path("/dev/shm"),(0,9,18) if step==512 else ())
    score.summarize(load(dest),record,step)


if __name__ == "__main__":
    check(__debug__ and os.environ.get("CODEX_HOOK")=="0" and not os.environ.get("W61_SLOTS"),"scope")
    t.set_num_threads(1)
    root = Path(sys.argv[1])
    name = sys.argv[2]
    if sys.argv[3]=="train":
        worker(root,name,load(root/"specs"/(name+".json")))
    else:
        evaluate(root,name,int(sys.argv[3]))
