"""Conditional replication on a second development block. Freeze the rule before reading any new outcomes."""
from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

from tools import rf_delivery02 as decision, rf_anchor02 as old, rf_online02 as online
from tools import rf_fixed02 as fixed
from tools.rf_pool import check,read,write,sha
from tools.rf_drift29 import receipt
from robofidelity import price02,twin02

ROOT=Path(__file__).resolve().parents[1]
CHAIN=("bwide02","bshare02","bbench02","btest02","bsolo02")
TRIALS={"bbench02":("fixed","simple","random"),"btest02":("direct","waves","dynamic")}
V3={"bwide02":"V24","bshare02":"B1","bsolo02":"B0"}
SUBJECTS=old.NEW[2]
VERDICT="876b2f9c02d54e2df0159a706bed3292e5c2d48706f364a0cf5b6eded640e76d"
BASE=("bsolo02/B0","bshare02/B1","bwide02/V24")
FIXED=(*BASE[1:],"bbench02/fixed")
SIMPLE=("bbench02/simple","bbench02/random")
CONTRASTS=(("btest02/direct","bbench02/random"),("btest02/direct","bbench02/fixed"),
           ("btest02/direct","bbench02/simple"),("btest02/dynamic","btest02/waves"),
           ("btest02/dynamic","btest02/direct"))


def cohort_source(block):
    """Bind only the second block to its replacement directory. Keep the frozen V3 learner untouched."""
    return {1:"roster02",2:CHAIN[0]}[block]


def describe(k):
    family,arm=k.split("/")
    if family=="move02":
        return dict(engine="online",selector="signed",interval=8)
    if family in ("price02","repack02"):
        return dict(engine="price",selector="priced" if family=="repack02" else arm,interval=8)
    if family=="twin02":
        return dict(engine="probe",selector=arm,interval=8)
    check(family in ("arena02","tempo02"),"eligible families")
    return dict(engine="online",selector=arm,interval=32 if family=="arena02" else 8)


def select(summary,methods):
    """Use first-cohort cold cost and the strongest eligible benchmarks. No identity-level exceptions."""
    if not summary.get("complete_baselines"):
        return dict(eligible=False,reason="first block lacks comparable B0, B1 and V24")
    required=(*decision.BASELINE,*decision.FIXED,*decision.SIMPLE)
    missing=[k for k in required if not (methods.get(k,{}).get("available") and methods[k]["accepted"])]
    if missing:
        return dict(eligible=False,reason="missing controls",missing=sorted(set(missing)))
    table=summary["screens"]["cold"]
    ok=table["methods"]
    eligible={}
    for k in decision.METHODS:
        if k not in ok:
            continue
        stamp=ok[k]
        # A scheme that never left the default quota cannot win as a variable-budget method.
        counts=methods[k].get("quota_histogram")
        if k.startswith(("price02/","repack02/")) and (not counts or not counts.get("256")):
            continue
        if stamp["at_least_15pct"] and stamp["vs_simple"]>1 and stamp["vs_B1"]>1:
            eligible[k]=stamp["time_s"]
    if not eligible:
        return dict(eligible=False,reason="no learned rule beats the eligible simple control and saves 15% over fixed")
    selected=min(eligible,key=lambda k:(eligible[k],k))
    candidate=describe(selected)
    # The fastest V3 control is already re-run. Include one non-V3 fixed implementation as well.
    hard=[k for k in decision.FIXED if k in ok and k.startswith("fixed02/")]
    fixed_key=min(hard,key=lambda k:(ok[k]["time_s"],k)) if hard else "fixed02/rowcone"
    matched_random=("arena02/" if candidate["interval"]==32 else "tempo02/")+"random"
    options=[k for k in decision.SIMPLE if k!=matched_random and k in ok]
    simple_key=(min(options,key=lambda k:(ok[k]["time_s"],k)) if options
                else matched_random.replace("random","physical"))
    return dict(eligible=True,chosen=selected,qualified_choices=eligible,rule=candidate,
                fixed=fixed_key,simple=simple_key,random=matched_random,scope="second development cohort only")


def design(name,prerequisite,ref=None):
    previous,stamp=prerequisite
    grant=dict(kind="admit",cpu=True,prior=previous,fp=stamp,
               hold=[f"../{previous}/lanes-complete.json#plan","==",stamp])
    tasks=dict(admit=grant)
    if name in V3:
        mode=V3[name]
        with patch.object(old,"source",cohort_source):
            v=old.design(2,mode)
        v[mode]["needs"]=["admit"]
        if mode!="V24":
            v[mode]["reference_plan"]=ref
        tasks.update(v)
        return tasks
    tasks["compile"]=dict(kind="kernel",needs=["admit"],cpu=True,cohort=2,reference=ref,parent="bwide02")
    roles=TRIALS[name]
    def spec(role,n):
        return dict(kind="train" if n==512 else "pilot",seeds=list(SUBJECTS),updates=n,cohort=2,
                    config=role,python="py42",layout=role if name=="btest02" else "direct",
                    needs=["compile"])
    # Fixed rowcone uses 4.0. Registration cannot know its selection, so dispatch that one arm
    # through a signed wrapper from the outer worker if needed.
    for i,order in ((1,roles),(2,roles[::-1])):
        for role in order:
            tasks[f"p{i}-{role}"]=spec(role,12)
    for role in roles:
        tasks["gate-"+role]=dict(kind="gate",config=role,cpu=True,needs=[f"p1-{role}",f"p2-{role}"])
        if name=="btest02" and role!="direct":
            tasks["gate-"+role]["needs"].append("p1-direct")
    last=[]
    for role in roles:
        j=spec(role,512)
        j["needs"].append("gate-"+role)
        if name=="btest02" and role!="direct":
            j["needs"].append("direct-report")
        j["after"]=last
        tasks[role]=j
        tests=[]
        for u in online.STEPS:
            key=f"{role}-u{u}"
            tasks[key]=dict(kind="judge",python="py40",source=role,step=u,cohort=2,needs=[role])
            tests.append(key)
        tasks[role+"-report"]=dict(kind="outcome",source=role,cpu=True,needs=[role,*tests])
        last=[role+"-report"]
    tasks["report"]=dict(kind="summary",cpu=True,after=list(tasks))
    return tasks


def jobs(root):
    def pin(k):
        d=root.parent/k
        h=sha(d/"plan.json")
        check(h==read(d/"registration.json")["plan"],"original plan")
        return h
    name=root.name
    old.v3.validate(root)
    check(pin("recount02")==VERDICT and sha(ROOT/"tools/rf_delivery02.py")==
          sha(root.parent/"recount02/repo/tools/rf_delivery02.py"),"first benchmark")
    prior="recount02" if name=="bwide02" else CHAIN[CHAIN.index(name)-1]
    ref=None if name=="bwide02" else pin("bwide02")
    for batch,paths in {
        "roster02":("tools/rf_anchor02.py",),
        "arena02":("tools/rf_online02.py","robofidelity/roll02.py","robofidelity/credit02.py"),
        "fixed02":("tools/rf_fixed02.py",),
        "twin02":("robofidelity/twin02.py",),
        "price02":("robofidelity/price02.py",),
    }.items():
        for path in paths:
            check(sha(ROOT/path)==sha(root.parent/batch/"repo"/path),"implementation drift "+path)
    return design(name,(prior,pin(prior)),ref)


def admit(root,j):
    base=root.parent
    prior=base/j["prior"]
    check(online.iso.binding(prior)==j["fp"] and online.iso.binding(base/"recount02")==VERDICT,
          "terminal and plan")
    state=read(prior/"lanes-complete.json")["states"]
    if root.name=="bwide02":
        if state["report"]!="done":
            return dict(eligible=False,reason="missing first-stage verdict")
        r=receipt(prior,"report")
        selection=select(r["summary"],r["all_methods"])
        selection["origin"]=sha(prior/"receipts/report.json")
        if selection["eligible"] and selection["rule"]["engine"]=="price" and selection["rule"]["selector"]=="priced":
            checked=receipt(base/"price02","cost")
            check(sha(base/"price02/plan.json")==checked["plan"]==
                  receipt(base/"recount02","read-price02")["fp"],"calibration identity")
            selection["tariff"]=dict(penalty=checked["surcharge"],cost_s=checked["measurement_s"]+
                    checked["collection_s"]+checked["fit_s"],proof=sha(base/"price02/receipts/cost.json"))
        return selection
    if state["admit"]!="done":
        return dict(eligible=False,reason="no advance from first development block")
    # Check the live process produced usable evidence, never condition on second-block score or speed.
    if j["prior"] in V3 and state[V3[j["prior"]]+"-report"]!="done":
        return dict(eligible=False,reason="missing V3 reproduction")
    locked=receipt(base/"bwide02","admit")
    return {k:v for k,v in locked.items() if k not in ("id","job","plan","started","ended","seconds")}


def dispatch(root,folder,j,selection):
    name=j["config"]
    if name=="fixed":
        arm=selection["fixed"].split("/")[1]
        return run_fixed(root,folder,j,arm)
    config=selection["rule"] if root.name=="btest02" else describe(selection[name])
    engine,mode=config["engine"],config["selector"]
    strategy=mode
    guard=nullcontext()
    if engine=="probe":
        guard=twin02.Twin(mode).install()
        strategy=twin02.RULES[mode]
    if engine=="price":
        penalty=selection["tariff"]["penalty"] if mode=="priced" else 0.
        guard=price02.Allocation(mode,penalty).install()
        strategy="signed"
    spec=dict(j,arm="priced",rule=strategy,interval=config["interval"],route="seven-small")
    with guard as diag:
        r=online.train(root,folder,spec)
    if engine!="online":
        count=spec["updates"]
        extra=diag.shadows*20
        check(diag.shadows==count*24*4*64 and extra*128==r["requested_steps"] and diag.active is None,
              "probe amount")
        info=dict(extra_steps=extra,probe_fallbacks=diag.replays,probe_device_s=diag.seconds,
                  diagnostic=diag.diagnostics)
        if engine=="price":
            rec=diag.totals(count)
            info.update(ledger=rec["updates"])
            r.update(quota_histogram={str(k):sum(v[1]==k for rows in rec["updates"].values()
                                                for v in rows) for k in price02.OPTIONS})
        write(folder/"probe.json",info)
        r.update(extra_steps=extra,probe_sha=sha(folder/"probe.json"))
    return dict(**r,actual_rule=config)


def fixed_worker(root,folder,j,arm):
    from tools import rf_drift29 as drift,rf_origin29 as origin
    spec=dict(j,config=arm,python="py40" if arm=="rowcone" else "py42",arm="stock" if arm in ("rowcone","official42") else arm,
              route="official" if arm in ("rowcone","official42") else "seven-small")
    # The pilot id is p1-fixed or p2-fixed. Read only that exact signed receipt
    # and its corresponding trace even when the worker dispatches a named method.
    tracefile=fixed.b.relay.tracefile
    def bound_receipt(d,k):
        return receipt(d,k.replace("-"+arm,"-fixed") if k in ("p1-"+arm,"p2-"+arm) else k)
    def bound_trace(path,row):
        check(row["id"] in ("p1-fixed","p2-fixed") and path.parent==root/"runs" and
              path.name==row["id"].replace("-fixed","-"+arm),"fixed pilot path")
        return tracefile(root/"runs"/row["id"],row)
    with patch.object(fixed,"receipt",bound_receipt),patch.object(fixed.b.relay,"tracefile",bound_trace):
        if arm=="rowcone":
            with origin.corrections("110") as tags,drift.flags("40",2):
                r=fixed.train(root,folder,spec)
            r.update(corrections=tags)
        else:
            r=fixed.train(root,folder,spec)
    return dict(**r,actual_rule=arm)


def run_fixed(root,folder,j,arm):
    import subprocess
    from tools.rf_batch26 import REPO
    check(arm in fixed.ARMS,"frozen fixed competitor")
    if arm!="rowcone":
        return fixed_worker(root,folder,j,arm)
    # Use py40 in a fresh process to avoid mixing the 4.0 and 4.2 shared libraries.
    binfile=root.parent/"next22/bin/py40"
    check(sha(binfile)==read(root/"plan.json")["wrappers"]["py40"],"interpreter binding")
    code=("from pathlib import Path; import sys; root=Path(sys.argv[1]); "
          "r=root/'repo'; sys.path[:0]=[str(r),str(r/'scripts'),str(r/'tools')]; "
          "from tools.rf_second02 import fixed_worker,read,write; "
          "folder=root/'runs'/sys.argv[2]; j=read(root/'plan.json')['jobs'][sys.argv[2]]; "
          "write(folder/'result.json',fixed_worker(root,folder,j,'rowcone'))")
    check(REPO==root/"repo","registered repo")
    subprocess.run([str(binfile),"-B","-u","-c",code,str(root),folder.name],check=True)
    return read(folder/"result.json")


def outcome(root,j):
    key=j["source"]
    chosen=receipt(root,"admit")
    actual=receipt(root,key)
    r=online.full.report(root,j)
    if root.name=="btest02" and key!="direct":
        q=online.match(root,key,root,"direct")
        different=[]
        for u in online.STEPS:
            a,b=online.raw(root,key,u),online.raw(root,"direct",u)
            check(a.keys()==b.keys(),"same cases")
            different.extend([u,*v] for v in a if a[v]!=b[v])
        r.update(eligible=r["eligible"] and q["eligible"] and not different,identity=q,different=different)
    costs=chosen.get("tariff",{}).get("cost_s",0.) if root.name=="btest02" else 0.
    start=actual["started_worker"]-actual["started"]
    elapsed=None if r["t6"] is None else r["t6"]+start
    validation=sum(receipt(root,k)["seconds"] for k in ("compile","p1-"+key,"p2-"+key,"gate-"+key))
    return dict(**r,control={k:sum(row[k] for row in r["final"].values())
                for k in ("strict","fall","joint_limit","nonfinite","warnings")},calibration_s=costs,
                validation_s=validation,online_with_setup=elapsed,first_use_s=None if elapsed is None else elapsed+costs,
                actual_rule=actual["actual_rule"],formal_speedup=None)


def measure(root,folder,j):
    with patch.object(old,"source",cohort_source):
        return measure_bound(root,folder,j)


def measure_bound(root,folder,j):
    k=j["kind"]
    if k=="admit":
        return admit(root,j)
    if root.name in V3:
        return old.measure(root,folder,j)
    if k in ("kernel","judge"):
        return online.measure(root,folder,j)
    if k in ("pilot","train"):
        return dispatch(root,folder,j,receipt(root,"admit"))
    if k=="gate":
        a,c=j["needs"][:2]
        out=online.b.compare(root/"runs"/a,receipt(root,a),root/"runs"/c,receipt(root,c))
        if root.name=="btest02" and j["config"]!="direct":
            other=online.match(root,a,root,"p1-direct")
            out.update(eligible=out["eligible"] and other["eligible"],peer=other)
        return out
    if k=="outcome":
        r=outcome(root,j)
    else:
        check(k=="summary","task")
        states={key:read(root/f"state/{key}.json")["state"] for key in j["after"]}
        r=dict(eligible=all(v=="done" for v in states.values()),states=states,formal_speedup=None,
               selected=receipt(root,"admit")["chosen"] if states["admit"]=="done" else None)
    write(folder/"comparison.json",r)
    return r
