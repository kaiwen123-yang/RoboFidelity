"""Prospective Go2 cost study. No GPU, shell, network or fitting in this module."""
from statistics import mean
from robofidelity.fuse_plan import check,POINTS,quality,compare_quality
from robofidelity.private21 import POLICIES

PILOT=("serial","dual","auto","peers","rounded","shape")
FIXED=("fine","low","period")
BUDGET=("pair","window","fast")
CONTROLS=("random","event","physical")
SCREEN=(*(k+s for k in FIXED for s in ("","_mv","_rn")),
        "shared","ratio","ratio_rn","ratio_shape","rank","net","net_auto",
        *(k+s for k in BUDGET for s in ("","_auto","_rn","_shape")),
        "fast_pack",*CONTROLS)
LONG=(*FIXED,"shared","ratio","rank",*CONTROLS,"twin","best")
RULES={"pair":"L_pair","window":"L_window","fast":"L_fast","rank":"L_rank","net":"L_net"}


def spec(arm,seeds,updates,layout,kernel,route=None):
    row=dict(arm=arm,seeds=list(seeds),updates=updates,layout=layout,kernel=kernel,legacy=False)
    if route is not None:row["route"]=route
    return row


def pilot():
    jobs={}
    for k in PILOT:
        seeds=list(range(992101,992109))
        if k=="peers":seeds=[992109,992104,992110,992103,992111,992102,992112,992101]
        route={"serial":"two","dual":"dual"}.get(k,"auto")
        jobs["pilot-"+k]=spec("L_fast",seeds,2,"dual",{"rounded":"roundjt","shape":"shape"}.get(k,"mvjt"),route)
    return jobs


def method(name,seeds,updates):
    base,_,suffix=name.partition("_")
    if base in FIXED:
        return spec({"fine":"high","low":"coarse","period":"period"}[base],seeds,updates,base,
                    {"":"fixed","mv":"mvjt","rn":"roundjt"}[suffix])
    if base in RULES:
        return spec(RULES[base],seeds,updates,"dual",{"rn":"roundjt","shape":"shape"}.get(suffix,"mvjt"),
                    {"":"dual","auto":"auto","rn":"auto","shape":"auto","pack":"pack"}[suffix])
    check(name in (*CONTROLS,"shared","ratio","ratio_rn","ratio_shape"),"unknown comparator")
    arm="L_"+base if base in CONTROLS else "L_ratio"
    return spec(arm,seeds,updates,"shared" if base=="shared" else "dual",
                "fixed" if base=="shared" else {"rn":"roundjt","shape":"shape"}.get(suffix,"mvjt"))


def screen():
    rows={}
    for i in (0,1):
        for key in (SCREEN if i==0 else SCREEN[::-1]):
            rows[f"s{i+1}-{key}"]=method(key,range(993101+i*8,993109+i*8),24)
    return rows


def twin(key):
    if key.endswith(("_auto","_rn","_mv","_pack","_shape")):return key.split("_")[0]
    return {"ratio":"shared"}.get(key)


def select(blocks,replay,route_saving):
    """Two order blocks, same masks for a backend claim and held-out proxy for a policy claim."""
    check(len(blocks)==2,"both orders")
    for b in blocks:
        check(set(b["times"])==set(SCREEN) and all(x>0 for x in b["times"].values()),"timers")
    def exact(key):return all(b["proofs"].get(key,{}).get("exact",False) for b in blocks)
    def ratio(a,b):return [r["times"][a]/r["times"][b] for r in blocks]
    def best_fixed(k):
        choices=[k]+[k+s for s in ("_mv","_rn") if exact(k+s) and max(ratio(k+s,k))<1]
        return min(choices,key=lambda j:mean(ratio(j,k)))
    fixed={k:best_fixed(k) for k in FIXED}
    eligible={}
    for k in BUDGET:
        for suffix in ("","_auto","_rn","_shape"):
            key=k+suffix
            comparisons={r:ratio(key,r) for r in ("shared","ratio",fixed["fine"])}
            same=exact(k+"_auto") and (suffix not in ("_rn","_shape") or exact(key))
            varying=all(b["off_quota"][key]>0 and b["cost_changes"][key]>0 for b in blocks)
            local=replay["methods"][RULES[k]]["proxy"]<=replay["uniform"]
            # If lookup lost to two streams on the switch trace, require actual PPO wins over
            # the identical private algorithm on two streams in BOTH orders.
            route_ok=not suffix or route_saving>0 or max(ratio(key,k))<1
            faster=all(max(v)<1 for v in comparisons.values()) and mean(comparisons["shared"])<=.96
            eligible[key]=dict(comparisons=comparisons,exact=same,local=local,dynamic=varying,
                route_ok=route_ok,faster=faster,eligible=all((same,local,varying,route_ok,faster)))
    choices=[k for k,d in eligible.items() if d["eligible"]]
    winner=min(choices,key=lambda k:mean(eligible[k]["comparisons"]["shared"])) if choices else None
    kernels={}
    for k in FIXED:
        compare={r:ratio(k+"_rn",r) for r in (k,k+"_mv")}
        ok=exact(k+"_rn") and exact(k+"_mv") and all(max(x)<1 and mean(x)<=.96 for x in compare.values())
        kernels[k]=dict(ratios=compare,eligible=ok)
    solver=[k for k in FIXED if kernels[k]["eligible"]]
    solver=min(solver,key=lambda k:mean(kernels[k]["ratios"][k+"_mv"])) if solver else None
    return dict(winner=winner,static_winner=solver,fixed=fixed,details=eligible,solver=kernels,
                scope="4 percent is a development threshold only. Check E12 before any speed conclusion.")


def expand(pick):
    jobs={}
    chosen=pick["winner"]
    static=pick["static_winner"]
    if chosen is None and static is None:return jobs
    if chosen:
        check(chosen.split("_")[0] in BUDGET,"private promotion")
        alt=chosen.split("_")[0] if "_" in chosen else chosen+"_auto"
        mapping=dict(pick["fixed"],shared="shared",ratio="ratio",rank="rank",
                     random="random",event="event",physical="physical",twin=alt,best=chosen)
    else:
        check(static in FIXED,"static promotion")
        mapping=dict(pick["fixed"],twin=static+"_mv",best=static+"_rn")
        mapping[static]=static
    for i in (0,1):
        for key in (list(mapping) if i==0 else list(mapping)[::-1]):
            jobs[f"q{i+1}-{key}"]=method(mapping[key],range(994101+i*8,994109+i*8),512)
    return jobs
