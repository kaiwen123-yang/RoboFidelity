"""Native trajectory audit for the 512-update exchange arm and the two video controls in transfer27."""
from __future__ import annotations

import json
from pathlib import Path
import os
import sys
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"scripts"),str(ROOT/"tools")]
from tools.rf_pool import check, read, sha

PLAN="1b32babeb34387f8f8682bdb87dc4fdfc6c87763db467eb5c20f478c5d526d7d"
MEMBERS="a9f02b29218c33dbd1a0a13939bbf6783419f2301cb88fca9a00df9859982135"
COLUMNS={
    "g1": ["held","failed","unsafe_bits","at_release","first_after","first_bits","last_exit","exit_bits"],
    "panda": ["held","failed","pad_count","first_both","max_pad_streak","lost_height","lost_position",
              "lost_width","lost_contact"]
}


def streak(valid):
    curr = peak = 0
    for ok in valid:
        curr = curr+1 if ok else 0
        peak = max(peak,curr)
    return curr,peak


def index(mask):
    return int(mask.argmax()) if mask.any() else -1


def body(signals):
    """First and final exit from the good region after the push, up to the first terminal event."""
    import numpy as np
    z, upright, drift2, speed2 = signals.T
    check(len(z)==125 and np.isfinite(signals).all(), "G1 observation")
    flags = ((z<=.69).astype(int)+2*(upright<=.94)+4*(drift2>=.04)+8*(speed2>=.25))
    unsafe = (z<.55).astype(int)+2*(upright<.70)+4*(drift2>.36)
    end = index(unsafe>0)
    good = flags==0
    held = streak(good & ~np.maximum.accumulate(unsafe>0))[0]
    before = end if end >= 0 else len(z)-1
    check(before>=27, "unexpected event before push removal")
    first = index(flags[27:before+1]>0)
    if first>=0:
        first+=27
    passed = np.flatnonzero(good[27:before+1])
    leave = 27+int(passed[-1])+1 if len(passed) else 27
    if leave>before:
        leave=-1
    return [held,end,int(unsafe[end]) if end>=0 else 0,int(flags[26]),first,
            int(flags[first]) if first>=0 else 0,leave,int(flags[leave]) if leave>=0 else 0]


def grasp(signals):
    import numpy as np
    z, drift2, width, contact = signals.T
    check(len(z)==80 and np.isfinite(signals).all(), "Panda observation")
    bad=(z<-.01)|(drift2>.09)
    conditions=(z>.10, drift2<.01, width<.009, contact>0)
    good=np.logical_and.reduce(conditions) & ~np.maximum.accumulate(bad)
    return [streak(good)[0],index(bad),int(contact.sum()),index(contact>0),streak(contact>0)[1],
            *[int((~v[-10:]).sum()) for v in conditions]]


def replay(root):
    import hashlib
    import numpy as np
    from tools import rf_transfer27 as study
    from robofidelity import cross22 as lib, platform26, transfer27 as sim
    check(os.environ.get("CUDA_VISIBLE_DEVICES")=="-1" and lib.mj.__version__=="4.2.0" and
          str(lib.t.__version__)=="2.8.0+cu128","native CPU")
    lib.t.set_num_threads(1)
    path=root/"upload/members.json"
    if not path.exists():
        path=root/"members.json"
    manifest=read(path)
    check(hashlib.sha256((json.dumps(manifest,sort_keys=True)+"\n").encode()).hexdigest()==MEMBERS and
          sha(root/"plan.json")==PLAN, "transfer evidence")
    def checked(k):
        check(sha(root/f"receipts/{k}.json")==manifest[f"receipts/{k}.json"]["sha256"], "score receipt")
        return study.prior_receipt(root,k)
    traces = {}
    for robot in ("g1","panda"):
        base = "ankle" if robot=="g1" else "zero"
        tests = {}
        for seed in [None,*study.prior.SEEDS]:
            actor = None
            label = base
            if seed is not None:
                label=str(seed)
                k=f"train-{robot}-{seed}-exchange"
                row=checked(k)
                ck=row["points"]["512"]
                check(ck["sha256"]==manifest[f"runs/{k}/u512.pt"]["sha256"],"publish")
                state=study.load(lib,root/f"runs/{k}/u512.pt",ck)
                check((state["robot"],state["seed"],state["update"])==(robot,seed,512),"model")
                nq,nv,nu=lib.SIZES[robot]
                actor,_=lib.network(nq+nv+nu+3,nu,"cpu",seed)
                actor.load_state_dict(state["actor"])
                actor.eval()
                target=row["terminal"]
            else:
                target=checked("basic-"+robot)[base]
            tests[label]=[]
            for scenario, ref in zip(study.PANELS,target,strict=True):
                points=[]
                class Watch(lib.Native):
                    def step(self,u,f):
                        super().step(u,f)
                        t=lib.t
                        q,v=self.q,self.v
                        if robot=="g1":
                            data=t.stack([q[:,2],1-2*q[:,4:6].square().sum(1),
                                          q[:,:2].square().sum(1),v[:,:2].square().sum(1)],1)
                        else:
                            home=t.as_tensor(self.m.key("pickup").qpos.copy(),dtype=t.float32)
                            pads={self.m.geom(k+"_finger_pad").id for k in ("left","right")}
                            cube=self.m.geom("box").id
                            contacts=[]
                            for obj in self.d:
                                touched={int(b if a==cube else a) for a,b in obj.contact.geom if a==cube or b==cube}
                                contacts.append(pads<=touched)
                            data=t.stack([q[:,11],(q[:,9:11]-home[9:11]).square().sum(1),
                                          (q[:,7:9].sum(1)-.04).abs(),t.tensor(contacts)],1)
                        points.append(data.numpy().copy())
                with patch.object(lib,"Native",Watch):
                    law=platform26.residual(ff=not (robot=="g1" and seed is None))
                    result=sim.evaluate_panel(lib,robot,actor,scenario,law)
                check(result==ref, "published panel drift")
                decoded=[]
                for i, signals in enumerate(np.stack(points,axis=1)):
                    item=body(signals) if robot=="g1" else grasp(signals)
                    check(item[:2]==[ref["result"]["hold"][i],ref["failed_at"][i]] and
                          float(signals[-10:,0].min())==ref["result"]["min_height"][i], "case")
                    if robot=="panda":
                        check(item[2]==ref["result"]["two_pads"][i],"pad count")
                    decoded.append(item)
                check(len(decoded)==48,"case width")
                tests[label].append(decoded)
            print(robot,label,"matched",file=sys.stderr,flush=True)
        traces[robot] = tests
    return dict(actors=list(study.prior.SEEDS),panels=list(study.PANELS),fields=COLUMNS,
                records=traces, plan=PLAN, members=MEMBERS, verified_evaluations=2*13*4*48)


def analyze(traces):
    from statistics import median
    from collections import Counter
    check(traces["plan"]==PLAN and traces["members"]==MEMBERS and traces["fields"]==COLUMNS and
          traces["actors"]==list(range(2651001,2651013)) and traces["panels"]==[2658101,2658102,2729101,2729102],
          "case configuration")
    results={}
    for robot,source in traces["records"].items():
        control = "ankle" if robot=="g1" else "zero"
        check(set(source)=={control,*map(str,traces["actors"])}, "identity set")
        for tag, indices in (("previous",(0,1)),("additional",(2,3))):
            table=[]
            for seed in traces["actors"]:
                for i in indices:
                    prev,trained=source[control][i],source[str(seed)][i]
                    check(len(prev)==len(trained)==48,"panel size")
                    table.extend((q,t) for q,t in zip(prev,trained,strict=True))
            lost=[t for q,t in table if q[0]>=10 and t[0]<10]
            gained=[t for q,t in table if q[0]<10 and t[0]>=10]
            z=dict(cases=len(table), lost=len(lost), gained=len(gained), success=sum(t[0]>=10 for _,t in table),
                   failed=sum(t[1]>=0 for _,t in table), control=sum(q[0]>=10 for q,_ in table))
            if robot=="g1":
                def loss_info(rows):
                    fs = [r for r in rows if r[1]>=0]
                    check(fs and all(27<=r[4]<=r[6]<=r[1] and r[2]>0 and r[7]>0 for r in fs),
                          "failure history")
                    return dict(n=len(fs), outside_at_release=sum(r[3]>0 for r in fs),
                                first_bits=dict(Counter(str(r[5]) for r in fs)),
                                exit_bits=dict(Counter(str(r[7]) for r in fs)),
                                unsafe_bits=dict(Counter(str(r[2]) for r in fs)),
                                drift_only_both=sum(r[3]==0 and r[5]==r[7]==4 for r in fs),
                                median_after_release_ms=median(20*(r[1]+1-27) for r in fs),
                                median_after_last_exit_ms=median(20*(r[1]-r[6]) for r in fs))
                z.update(any_failure=loss_info([t for _,t in table]),lost_failure=loss_info(lost))
            else:
                z.update(no_contact=sum(r[2]==0 for r in lost),too_few=sum(r[2]<10 for r in lost),
                         insufficient_streak=sum(r[4]<10 for r in lost),
                         failed_final_condition=[sum(r[j]>0 for r in lost) for j in (5,6,7,8)],
                         all_final_contact=sum(r[8]==0 for r in lost),
                         all_final_contact_missed_height=sum(r[8]==0 and r[5]>0 for r in lost))
            results.setdefault(robot,{})[tag]=z
    return results


if __name__=="__main__":
    result=replay(Path(sys.argv[1]))
    result["analysis"]=analyze(result)
    with Path(sys.argv[2]).open("x",encoding="utf8",newline="\n") as f:
        json.dump(result,f,separators=(",",":"),allow_nan=False,sort_keys=True)
        f.write("\n")
