"""Predeclared generation eight. Calibration data do not choose scheduler order or seeds."""
from statistics import mean
from robofidelity.blend_specs import PATHS,pilot,spec
from robofidelity.cost_plan import method
from robofidelity.fuse_plan import check

FIXED=("fine","low","period","ratio")
ARMS={"fast":"L_fast","window":"L_window","draw":"L_draw","rank":"L_rank","safe":"L_safe"}
ROUTES={"":"olddual","_serial":"oldserial","_ns":"native_s","_fork":"native",
        "_common":"common","_wave":"wave","_double":"double"}
SCREEN=(*FIXED,*(k+s for k in ("fast","window","draw","rank") for s in ROUTES),
        "fast_sync","window_sync","safe","safe_wave")
CANDIDATES=(*(k+s for k in ("fast","window","draw","rank") for s in ("_fork","_wave","_common","_double")),
            "safe_wave")


def recipe(key,seeds,n):
    if key in (*FIXED,"event","physical","random"):
        return method(key,seeds,n)
    arm,sep,s=key.partition("_")
    path="wave" if s=="sync" else ROUTES[sep+s]
    return spec(ARMS[arm],seeds,n,path,"roundjt",s!="sync")


def cases(phase,start,updates,choices):
    result={}
    for i in range(2):
        seeds=range(start+i*8,start+8+i*8)
        for label,key in (choices if i==0 else choices[::-1]):
            result[f"{phase}{i+1}-{label}"]=recipe(key,seeds,updates)
    return result


def screen():
    return cases("s",1012101,24,[(k,k) for k in SCREEN])


def choose(reports,cpu):
    check(len(reports)==2 and all(set(b["times"])==set(SCREEN) and min(b["times"].values())>0
         for b in reports),"screen coverage")
    def exact(k):return all(r["proofs"][k]["exact"] for r in reports)
    evidence={}
    for key in CANDIDATES:
        ref=key.split("_")[0]
        tests=[ref,"fine","ratio"]
        if ref!="safe":tests.append(ref+"_serial")
        else:tests.append("draw")
        ratios={k:[r["times"][key]/r["times"][k] for r in reports] for k in tests}
        valid=exact(key) and (ref=="safe" or exact(ref+"_serial"))
        support=ref!="safe" or (cpu["outcomes"]["stable32_random"]["consistent"] and
                   all(r["veto"]["accepted"]>0 and r["veto"]["changed"]>0 for r in reports))
        ready=valid and support and all(max(v)<1 for v in ratios.values()) and mean(ratios[ref])<=.96
        evidence[key]=dict(reference=ref,exact=valid,support=support,ratios=ratios,eligible=ready)
    candidates=[k for k in evidence if evidence[k]["eligible"]]
    fallback=[k for k,v in evidence.items() if v["exact"] and v["support"]]
    choice=min(candidates or fallback,key=lambda k:mean(evidence[k]["ratios"][evidence[k]["reference"]]),
               default=None)
    return dict(candidate=choice,reference=evidence[choice]["reference"] if choice else None,
                promotable=bool(candidates),evidence=evidence)


def recheck(short):
    if not short["candidate"]:return {}
    return cases("r",1013101,24,[("reference",short["reference"]),("repeat",short["reference"]),
                                  ("candidate",short["candidate"]),("high","fine")])


def decide(short,blocks):
    if not short["candidate"]:
        check(not blocks,"empty")
        return dict(short,winner=None,tests=[])
    check(len(blocks)==2,"missing repeat")
    tests=[]
    for b in blocks:
        t=b["times"]
        ref=min(t["reference"],t["repeat"])
        noise=abs(t["reference"]-t["repeat"])/ref
        ratio=t["candidate"]/ref
        ok=(not b["shared"] and b["proofs"]["candidate"]["exact"] and b["proofs"]["repeat"]["exact"]
            and ratio<1 and 1-ratio>noise and t["candidate"]<t["high"])
        tests.append(dict(ok=ok,noise=noise,ratio=ratio))
    accepted=short["promotable"] and all(a["ok"] for a in tests) and mean(v["ratio"] for v in tests)<=.96
    return dict(short,tests=tests,winner=short["candidate"] if accepted else None)


def long_runs(choice):
    if not choice["winner"]:return {}
    rows=[(k,k) for k in (*FIXED,"random","event","physical")]
    return cases("q",1014101,512,rows+[("twin",choice["reference"]),("best",choice["winner"])])


def expand(choice):
    return {**recheck(choice),**long_runs(choice)}
