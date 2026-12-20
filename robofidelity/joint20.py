"""Registered Go2 schedule, workload and control endpoints. Pure Python."""
from statistics import mean

POINTS = tuple(range(64, 513, 64))
SHORT = ("gray", "joint", "groups", "protected", "tail", "clock", "period", "fine")
LONG = ("fine", "gray", "joint", "period", "protected", "clock")
SMOKE = ("sm-gray", "sm-joint", "sm-groups")


def matrix():
    jobs = {}
    for stage, arms, updates, first in (("p", SHORT, 24, 967101), ("f", LONG, 512, 968101)):
        for b in (1, 2):
            seeds = list(range(first+8*(b-1), first+8*b))
            order = list(arms if b==1 else reversed(arms))
            if stage=="p" and b==1:
                order.extend(("solo", "reverse"))
            for arm in order:
                method = {"groups":"gray", "joint":"gray", "solo":"gray",
                          "reverse":"gray", "tail":"protected"}.get(arm, arm)
                ids = seeds[:1] if arm=="solo" else seeds[::-1] if arm=="reverse" else seeds[:]
                jobs[f"{stage}{b}-{arm}"] = dict(arm=method, group=4 if arm=="groups" else 8,
                    seeds=ids, updates=updates, variant="indexed" if arm in ("joint","tail") else "fixed")
    return jobs


def promotion(checks, ratios):
    """This gate allows a full cost measurement, never certifies a speedup."""
    required = {"p1-"+k for k in ("groups","solo","reverse","joint","tail")}
    required.update({"p2-groups","p2-joint","p2-tail"})
    if not required <= checks.keys() or len(ratios)!=2:
        raise ValueError("incomplete gate")
    grouping = all(checks[k] for k in required if k.endswith(("groups","solo","reverse")))
    exact = all(checks[k] for k in required)
    return dict(grouping=grouping, exact=exact, joint=exact and min(ratios)<=1.10,
                both_slow=min(ratios)>1.10, loop_ratios=ratios, tests=checks)


def endpoints(scores):
    """Use complete cohorts. Keep repeated passage separate from final success."""
    if set(scores)!=set(POINTS):
        raise ValueError("missing independent assessment")
    seeds = list(scores[512])
    if len(seeds)!=8 or any(set(scores[u])!=set(seeds) for u in POINTS):
        raise ValueError("seed mismatch")
    first = {}
    for s in seeds:
        first[s] = next((u for u in POINTS[1:] if scores[u-64][s]["attained"]
                         and scores[u][s]["attained"]), None)
    final = scores[512]
    return dict(first_pair=first, sustained=sum(u is not None for u in first.values()),
                final_hits=sum(v["attained"] for v in final.values()),
                pass_rate=sum(v["passed"] for v in final.values())/7680,
                fall_rate=sum(v["fall"] for v in final.values())/9216,
                limit_events=sum(v["joint_limit"] for v in final.values()),
                nonfinite=sum(v["nonfinite"] for v in final.values()))


def paired(rows, name, base):
    """Complete-block estimate, not a significance test or a paper claim."""
    if set(rows)!={1,2}:
        raise ValueError("missing block")
    out = []
    for b in (1,2):
        ref, alt = rows[b][base],rows[b][name]
        if ref["seeds"]!=alt["seeds"] or len(ref["seeds"])!=8 or ref["initial"]!=alt["initial"]:
            raise ValueError("unpaired comparison")
        out.append(dict(block=b,pass_pp=100*(alt["pass_rate"]-ref["pass_rate"]),
                        fall_pp=100*(alt["fall_rate"]-ref["fall_rate"]),
                        sustained_delta=alt["sustained"]-ref["sustained"],
                        train_saving_pct=100*(1-alt["train_s"]/ref["train_s"]),
                        total_saving_pct=100*(1-alt["total_s"]/ref["total_s"]),
                        clean=not (alt["limit_events"] or alt["nonfinite"])))
    return dict(blocks=out,mean_total_saving_pct=mean(x["total_saving_pct"] for x in out),
                screen=all(x["clean"] and x["pass_pp"]>=-2 and x["fall_pp"]<=0
                           and x["sustained_delta"]>=0 and x["total_saving_pct"]>=15 for x in out))
