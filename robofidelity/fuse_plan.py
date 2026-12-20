"""Fixed decisions for the Go2 execution study. Offline and dependency-free."""
from statistics import mean

PILOTS=("ref","lean","dual","both","move")
SCREEN=("legacy","shared","pack","rotate","two","dual","dualjt","dualmv","both","sharedjt",
        "fine","fastfine","low","fastlow","period","fastperiod","random","event","physical")
LONG=("fine","shared","best","low","period","random","event","physical")
CHOICES=("pack","dual","dualjt","dualmv","both","sharedjt")
POINTS=tuple(range(64,513,64))


def check(ok,why):
    if not ok:
        raise ValueError(why)


def spec(kind,seeds,updates,selected=None,fast_fixed=()):
    if kind.startswith("fast") and kind[4:] in ("fine","low","period"):
        kind=kind[4:]
        fast_fixed=(kind,)
    route={"fine":"fine","fastfine":"fine","low":"low","period":"period",
           "legacy":"shared","ref":"shared","lean":"shared","move":"rotate",
           "dualjt":"dual","dualmv":"dual","both":"dual","sharedjt":"shared"}
    kernel={"move":"mvjt","dualjt":"jt18","dualmv":"mv","both":"mvjt","sharedjt":"mvjt","fastfine":"mvjt"}
    arm={"fine":"high","fastfine":"high","low":"coarse","period":"period","event":"L_event",
         "random":"L_random","physical":"L_physical"}.get(kind,"L_ratio")
    path=kind
    if kind=="best" or kind in ("event","random","physical"):
        path=selected or "dual"
    solver="mvjt" if kind in fast_fixed else kernel.get(path,"fixed")
    return dict(arm=arm,seeds=list(seeds),updates=updates,kernel=solver,
                layout=route.get(path,path),legacy=kind in ("legacy","ref"))


def cases():
    pilots={"pilot-"+k:spec(k,range(982101,982109),2) for k in PILOTS}
    trials={}
    for i in (0,1):
        for k in (SCREEN if i==0 else SCREEN[::-1]):
            trials[f"s{i+1}-{k}"]=spec(k,range(983101+8*i,983109+8*i),24)
    return pilots,trials


def expand(selection):
    if selection["winner"] is None:
        return {}
    order={}
    for i in (0,1):
        for k in (LONG if i==0 else LONG[::-1]):
            order[f"q{i+1}-{k}"]=spec(k,range(984101+8*i,984109+8*i),512,
                                         selection["winner"],selection["fast_fixed"])
    return order


def select(scores,exact):
    """Promote only after exact comparisons and two same-direction timing blocks."""
    check(set(scores)==set(exact)=={1,2},"incomplete blocks")
    for i in scores:
        check(set(scores[i])==set(SCREEN) and all(x>0 for x in scores[i].values()),"missing time")
    def passes(key):
        return all(exact[b].get(key,False) for b in (1,2))
    def ratio(key,ref):
        return [scores[b][key]/scores[b][ref] for b in (1,2)]
    fast=[k for k in ("fine","low","period") if passes("fast"+k) and max(ratio("fast"+k,k))<1]
    reference="fastfine" if "fine" in fast else "fine"
    evidence={}
    for k in CHOICES:
        a=ratio(k,"shared")
        b=ratio(k,reference)
        ok=passes(k) and passes("legacy") and passes("rotate")
        # A four-percent or better mean execution gain must not hide a losing order.
        evidence[k]=dict(vs_shared=a,vs_high=b,exact=ok,
                         eligible=ok and max(a)<1 and mean(a)<=.96 and max(b)<1)
    valid=[k for k,v in evidence.items() if v["eligible"]]
    winner=min(valid,key=lambda k:mean(evidence[k]["vs_shared"])) if valid else None
    return dict(winner=winner,fast_fixed=fast,candidates=evidence,reference=reference,
                scope="development filter only, no claims about qualified throughput")


def quality(rows,times):
    """Count a learner once, on the second consecutive qualifying receipt."""
    check(set(rows)==set(times)==set(POINTS),"all eight points required")
    ids=set(rows[512])
    check(len(ids)==8 and all(set(r)==ids for r in rows.values()),"incomplete identities")
    check(all(0<times[a]<times[b] for a,b in zip(POINTS,POINTS[1:])),"chronological E12")
    events={}
    for s in sorted(ids):
        ok=[]
        for u in POINTS:
            q=rows[u][s]
            passed=(q["passed"]>=816 and min(q[x] for x in ("straight","now","lag30"))>=256
                    and q["fall"]<=11 and not (q["joint_limit"] or q["nonfinite"]))
            check(bool(q["attained"])==passed,"E12 rule drift")
            if passed:ok.append(u)
        end=next((u for u in ok if u-64 in ok),None)
        events[str(s)]=dict(first=end-64 if end else None,confirmed=end,
                            first_s=times[end-64] if end else None,ready_s=times[end] if end else None)
    final=list(rows[512].values())
    confirmed=sum(v["confirmed"] is not None for v in events.values())
    return dict(events=events,confirmed=confirmed,failed=8-confirmed,final_hits=sum(t["attained"] for t in final),
                pass_rate=sum(t["passed"] for t in final)/7680,fall_rate=sum(t["fall"] for t in final)/9216,
                violations=sum(t["joint_limit"]+t["nonfinite"] for t in final),
                observed_s=times[512],per_wall_hour=3600*confirmed/times[512])


def compare_quality(alt,ref):
    """No speed claim when no qualified reference exists. Failures are right-censored."""
    cap=min(alt["observed_s"],ref["observed_s"])
    def details(d):
        return dict(restricted_s=mean(min(v["ready_s"] or cap,cap) for v in d["events"].values()),
                    by_horizon=sum(v["ready_s"] is not None and v["ready_s"]<=cap for v in d["events"].values()))
    def ready(d):
        return sorted(x["ready_s"] for x in d["events"].values() if x["ready_s"] is not None)
    a,b=ready(alt),ready(ref)
    equal_cost=a[len(b)-1] if b and len(a)>=len(b) else None
    saving=100*(1-equal_cost/b[-1]) if equal_cost is not None else None
    ok=bool(b and len(a)>=len(b) and alt["final_hits"]>=ref["final_hits"] and not alt["violations"]
            and not ref["violations"] and alt["pass_rate"]>=ref["pass_rate"]-.02
            and alt["fall_rate"]<=ref["fall_rate"])
    return dict(horizon_s=cap,alternative=details(alt),baseline=details(ref),quality_guard=ok,
                target=len(b),matched_saving_pct=saving if ok else None,
                fixed_saving_pct=100*(1-alt["observed_s"]/ref["observed_s"]),
                preliminary_only=True)
