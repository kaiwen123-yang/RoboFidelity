"""One-process fixed V3 against exactly the same 24 identities, clock and captured E12 as anchor27."""
from __future__ import annotations

from tools import rf_anchor27 as anchor,rf_outcome27 as evaluation,rf_long26
from tools.rf_pool import check,read,sha,write
from tools.rf_reconcile26 import signature,score,STEPS

PRIOR="b68ea08ac403b38c267bf7d14534e7acf7c339eed540e7f73c942bb35523db7f"
MODE="V24"
PEERS={"B1":("anchor27","B1"),"B0":("single27","B0"),"fixed":("long26","graph-2-2"),
       "periodic":("full27","periodic"),"joint":("full27","priced")}


def design():
    jobs=anchor.design(MODE)
    jobs["report"]=dict(kind="summary",after=list(jobs),cpu=True,python="py40")
    return jobs


def jobs(root):
    check(sha(root.parent/"twin27/plan.json")==PRIOR,"superseded device order")
    anchor.validate(root)
    for batch,_ in PEERS.values():
        stamp=evaluation.stamp(batch)
        check(stamp==read(root.parent/batch/"registration.json") and
              sha(root.parent/batch/"plan.json")==stamp["plan"],"comparison plan")
    return design()


def current(root):
    """Audit this batch using the signed prerequisite jobs. The report itself is not yet terminal."""
    plan=read(root/"plan.json")
    h=sha(root/"plan.json")
    check(read(root/"registration.json")["plan"]==h and plan["jobs"]==design(),"design")
    def receipt(k):
        r=read(root/f"receipts/{k}.json")
        state=read(root/f"state/{k}.json")["state"]
        check(r["plan"]==h and r["job"]==plan["jobs"][k] and r["id"]==k and
              state in ("done","negative") and r["eligible"]==(state=="done"),"job "+k)
        return r
    key=MODE+"-report"
    state=read(root/f"state/{key}.json")["state"]
    if state not in ("done","negative"):
        return dict(available=False,reason=state)
    tr=receipt(MODE)
    z=receipt(key)
    goal=anchor.K
    check(tr["work"]==24*512*32*512 and len(tr["groups"])==1 and
          tr["groups"][0]["order"]==[list(anchor.IDS)],"workload")
    t=0.
    for step in STEPS:
        name=f"{MODE}-u{step}"
        r=receipt(name)
        out=root/"runs"/name
        meta,=r["recorded"]
        check(meta["score"]==sha(out/"group0.json") and meta["raw"]==sha(out/"group0-rows.json")
              and r["mode"]=="captured","external evidence")
        raw=read(out/"group0-rows.json")
        from tools import rf_wide_eval
        check(raw["worlds"]==27648 and raw["physics_steps"]==27648*60000 and
              raw["mjwarp"]=="4.0.0" and len(raw["rows"])==72 and rf_wide_eval.reduce(raw)==r["rows"],
              "raw scores")
        check(len(r["rows"])==24 and sorted(v["seed"] for v in r["rows"])==list(anchor.IDS),"identities")
        elapsed=meta["returned"]-tr["started_worker"]
        check(elapsed>t and elapsed>tr["train_s"],"time order")
        t=elapsed
        for row in r["rows"]:
            s=str(row["seed"])
            score(row)
            check(row["update"]==step and row["checkpoint"]==tr["checkpoints"][s][str(step)]
                  and r["clock"][s]==t,"weight binding")
    reduced=rf_long26.summarize(root,plan["jobs"][key])
    check(signature(reduced)==signature({k:z[k] for k in reduced}),"summary changed")
    check(z["wall_s"]==t and z["target"]==goal and z["n"]==len(z["deliveries"]),"clock")
    t6=z["deliveries"][goal-1] if z["n"]>=goal else None
    quality=evaluation.review.scores(list(z["final"].values()))
    return dict(available=True,form=MODE,n=z["n"],target=goal,t6=t6,full_s=t,work=tr["work"],
                retained=z["retained"],reproducible=z["eligible"],confirmed=z["confirmations"],
                train_s=z["train_s"],exam_s=z["judge_s"],policies_per_h=z["rate"],control=quality,
                by_id={s:[r["strict"],r["fall"]] for s,r in z["final"].items()},
                details=dict(matched=z["matched"],first=tr["first"],warning_actions=tr["warning_actions"]))


def comparisons(cases):
    return {a+"_to_"+b:evaluation.compare_outcomes(cases[a],cases[b])
            for a,b in (("B0",MODE),("B1",MODE),(MODE,"fixed"),(MODE,"periodic"),(MODE,"joint"))}


def table(cases,ratios):
    def val(v):
        return "NA" if v is None else f"{v:.3f}"
    names={MODE:"原 V3 直接 24 份","B0":"独立","B1":"原 V3 三组各八份","fixed":"固定八席图",
           "periodic":"周期","joint":"联合候选"}
    lines=["# 直接 24 份和其他开发方案","","同一开发名单和六份确认目标。设备时间以秒计，识别性和费用条件另验。",
           "","| 方法 | 确认 | 保持 | 末轮成功 | 跌倒 | 训练 | 交六份 | 全部完成 |",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for k in ("B0","B1",MODE,"fixed","periodic","joint"):
        r=cases[k]
        if r["available"]:
            fields=(r["n"],r["retained"],r["control"]["strict"],r["control"]["fall"],
                    val(r["train_s"]),val(r["t6"]),val(r["full_s"]))
        else:
            fields=["NA"]*7
        lines.append("| "+names[k]+" | "+" | ".join(map(str,fields))+" |")
    lines.append("")
    for k,r in ratios.items():
        a,b=k.split("_to_")
        credit=r["speed_credit"]
        lines.append("- "+names[b]+" 相对 "+names[a]+" 的开发比为 "+val(credit)+
                     ("，质量、证据或复现条件未齐。" if credit is None else " 倍。"))
    lines.append("\n速度比为对手交六份时间除以当前方案交六份时间。该表为单区组开发，不含首次校准摊销。正式 B2 和十倍仍需另验。")
    return "\n".join(lines)+"\n"


def measure(root,folder,job):
    if job["kind"]!="summary":
        return anchor.measure(root,folder,job)
    this=current(root)
    cases={MODE:this}
    for name,(batch,arm) in PEERS.items():
        cases[name]=evaluation.outcome(root.parent,batch,arm)
    ratios=comparisons(cases)
    text=table(cases,ratios)
    (folder/"delivery.txt").write_text(text,encoding="utf8")
    write(folder/"comparison.json",dict(cases=cases,comparisons=ratios))
    return dict(eligible=this["available"] and this["reproducible"] and this["t6"] is not None,
                cases=cases,comparisons=ratios,formal=False,scored=sha(folder/"comparison.json"))
