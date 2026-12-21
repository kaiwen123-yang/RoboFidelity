"""Go2 fixed screen and isolated recheck. Keep timing denominators separate from control."""
from statistics import mean
from robofidelity.impact_specs import job,pilot
from robofidelity.fuse_plan import POINTS,check
from robofidelity.cost_plan import method

FIXED=("fine","low","period")
KERNELS={"":"fixed","_m":"mvjt","_r":"roundjt","_d":"deep","_w":"relay"}
ROUTES={"":("olddual","roundjt"),"_s":("oldserial","roundjt"),"_m":("olddual","mvjt"),
        "_serial":("serial","roundjt"),"_zip":("zip","roundjt"),"_pay":("zip","roundjt"),
        "_double":("double","roundjt"),"_reverse":("reverse","roundjt"),"_burst":("burst","roundjt"),
        "_deep":("zip","deep"),"_relay":("double","relay")}
ARMS={"fast":"L_fast","window":"L_window","rank":"L_rank","draw":"L_draw",
      "net4":"L_net4","evt4":"L_evt4"}
CONTROLS=("ratio","random","event","physical")
SCREEN=(*(k+s for k in FIXED for s in KERNELS),*CONTROLS,*("fast"+s for s in ROUTES),
        *(k+s for k in ("rank","window") for s in ("","_deep","_relay")),"draw","draw_zip","net4","evt4")
CANDIDATES=(*(k+s for k in FIXED for s in ("_d","_w")),
            *(k+s for k in ("fast","rank","window") for s in ("_deep","_relay")),
            "fast_zip","fast_double","fast_burst","fast_reverse")


def recipe(key,seeds,updates):
    group,sep,rest=key.partition("_")
    suffix=sep+rest
    if group in FIXED:
        return dict(method(group,seeds,updates),kernel=KERNELS[suffix])
    if group in CONTROLS:return method(key,seeds,updates)
    if group in ("net4","evt4"):suffix="_zip"
    mode,kernel=ROUTES[suffix]
    return job(ARMS[group],seeds,updates,mode,kernel,known=suffix!="_pay")


def sequence(stage,items,start,updates):
    jobs={}
    for i in (0,1):
        seeds=range(start+i*8,start+8+i*8)
        for key,arm in (items if i==0 else items[::-1]):
            jobs[f"{stage}{i+1}-{key}"]=recipe(arm,seeds,updates)
    return jobs


def screen():
    return sequence("s",[(k,k) for k in SCREEN],1003101,24)


def base(key):
    return key.split("_",1)[0]


def comparisons(key):
    g=base(key)
    if g in FIXED:return [g,g+"_m",g+"_r"]
    if g=="fast":return [g,"fast_s","fast_m"]
    return [g]


def choose(blocks):
    check(len(blocks)==2,"orders")
    for b in blocks:
        check(set(b["times"])==set(SCREEN) and all(t>0 for t in b["times"].values()),"coverage")
    def exact(k):
        return k==base(k) or all(b["proofs"][k]["exact"] for b in blocks)
    def ratios(k,ref):
        return [b["times"][k]/b["times"][ref] for b in blocks]
    def strongest(g):
        valid=[k for k in comparisons(g) if exact(k)]
        return min(valid,key=lambda k:mean(ratios(k,g)))
    fixed={g:strongest(g) for g in FIXED}
    candidates={}
    for k in CANDIDATES:
        group=base(k)
        refs=comparisons(k)
        checks=all(exact(v) for v in [k,*refs])
        paired=[min(b["times"][x] for x in refs) for b in blocks]
        r=[b["times"][k]/v for b,v in zip(blocks,paired,strict=True)]
        other={} if group in FIXED else {f:ratios(k,f) for f in ("ratio",fixed["fine"])}
        eligible=checks and max(r)<1 and mean(r)<=.96 and all(max(v)<1 for v in other.values())
        candidates[k]=dict(exact=checks,paired=r,additional=other,eligible=eligible,reference=strongest(group))
    choices=[k for k in CANDIDATES if candidates[k]["eligible"]]
    # A shared-card negative is still rechecked once for interference but cannot
    # be promoted retrospectively by a good isolated result alone.
    fallback=[k for k in CANDIDATES if candidates[k]["exact"]]
    winner=min(choices or fallback,key=lambda k:mean(candidates[k]["paired"]),default=None)
    if winner is None:return dict(candidate=None,promotable=False,fixed=fixed,details=candidates)
    return dict(candidate=winner,promotable=bool(choices),fixed=fixed,details=candidates,
                reference=candidates[winner]["reference"])


def recheck(pick):
    key=pick["candidate"]
    if not key:return {}
    items=[("reference",pick["reference"]),("repeat",pick["reference"]),("candidate",key)]
    if base(key) not in FIXED:items.append(("high",pick["fixed"]["fine"]))
    return sequence("r",items,1004101,24)


def decide(pick,results):
    if not pick["candidate"]:
        check(not results,"unexpected recheck")
        return dict(pick,winner=None,checks=[])
    check(len(results)==2,"coverage")
    checks=[]
    for res in results:
        t=res["times"]
        control=abs(t["reference"]-t["repeat"])/min(t["reference"],t["repeat"])
        ratio=t["candidate"]/min(t["reference"],t["repeat"])
        stable=all(res["proofs"][k]["exact"] for k in ("candidate","repeat"))
        ok=(stable and not res["shared"] and ratio<1 and 1-ratio>control
            and ("high" not in t or t["candidate"]<t["high"]))
        checks.append(dict(noise=control,ratio=ratio,exact=stable,ok=ok))
    passes=pick["promotable"] and all(v["ok"] for v in checks) and mean(v["ratio"] for v in checks)<=.96
    return dict(pick,winner=pick["candidate"] if passes else None,checks=checks)


def long_runs(pick):
    if not pick["winner"]:return {}
    key=pick["winner"]
    check(key in CANDIDATES,"unknown winner")
    items=[(k,pick["fixed"][k]) for k in FIXED]
    if base(key) not in FIXED:
        items.extend((k,k) for k in (*CONTROLS,"draw","net4","evt4"))
    else:
        # The fastest reference for this fixed arm is already present.
        items=[(k,v) for k,v in items if k!=base(key)]
    items.extend([("twin",pick["reference"]),("best",key)])
    return sequence("q",items,1005101,512)


def expand(pick):
    return {**recheck(pick),**long_runs(pick)}
