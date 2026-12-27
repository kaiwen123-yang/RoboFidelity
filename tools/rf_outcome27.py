"""Single-pass analyses of already signed development jobs. Never touches the scheduler or the GPU."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import statistics as stats
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import rf_review27 as review, rf_relay26 as relay, rf_long26
from tools.rf_pool import check, read, sha
from tools.rf_reconcile26 import STEPS, score, timeline, signature

DENOMINATOR = 6
NAMES = ("resume27","history27","palm27","readout27","route27","grip27","anchor27","budget27","full27","single27")


def stamp(name):
    return read(ROOT/f"data/review{name[-2:]}/{name}.json")


class Record:
    """Read after the signed terminal event. The independent publisher may still be running."""
    def __init__(self, base, name):
        self.name, self.top = name, base/name
        ref = stamp(name)
        self.h = ref["plan"]
        self.plan = read(self.top/"plan.json")
        end = read(self.top/"lanes-complete.json")
        check(read(self.top/"registration.json") == ref and sha(self.top/"plan.json") == end["plan"] == self.h
              and self.plan["source"] == ref["source"] and self.plan["deadline"] is None
              and self.plan["jobs"] == ref["jobs"] and ref["jobs"].keys() == end["states"].keys(),
              name+" contract")
        self.states = end["states"]
        check(set(self.states.values()) <= {"done","failed","blocked","negative","skipped"}, "not terminal")
        self.files = {}
        ledger = self.top/"upload/verified.json"
        if ledger.exists():
            z = read(ledger)
            check(z["plan"] == self.h and z["members"] == sha(self.top/"upload/members.json"), "ledger")
            self.expected = read(self.top/"upload/members.json")
        elif (self.top/"members.json").exists():
            self.expected = read(self.top/"members.json")
        else:
            self.expected = None

    def item(self, key):
        path = self.top/key
        size = path.stat().st_size
        meta = dict(bytes=size,sha256=sha(path))
        if self.expected is not None:
            check(meta == self.expected[key], "archived member "+key)
        self.files[key] = meta
        return read(path)

    def receipt(self, name):
        rec = self.item(f"receipts/{name}.json")
        state = self.states[name]
        check(state in ("done","negative") and rec["plan"] == self.h and rec["id"] == name and
              rec["job"] == self.plan["jobs"][name] and rec["eligible"] == (state == "done") and
              rec["seconds"] >= 0, "receipt "+name)
        return rec

    def proof(self):
        return dict(plan=self.h, source=self.plan["source"], states=dict(Counter(self.states.values())),
                    terminal=sha(self.top/"lanes-complete.json"), evidence_count=len(self.files),
                    read_members_sha256=signature(self.files),
                    exceptions={k:s for k,s in self.states.items() if s!="done"})


def matched(candidate, reference):
    """Paired by immutable seed. Repeated timing order and test cases never inflate the interval."""
    check(candidate.keys() == reference.keys() and len(reference) >= 2, "identities")
    out = {}
    for i,k,n in ((0,"strict_pp",960), (1,"falls_pp",1152)):
        values = lambda x: [[100*x[s][i]/n for s in sorted(x)]]
        out[k] = review.summary(values(reference), values(candidate))
    return out


def repaired(base):
    before, after = Record(base,"relay26"), Record(base,"resume27")
    results, repeats, fixes = {}, {}, {}
    for name in relay.METHODS:
        originals = [r for r in (before,after) if r.states.get("judge-"+name) == "done"]
        if not originals:
            continue
        check(len(originals) == 1, "duplicate trial")
        source, = originals
        x = review.endpoint(source,name)
        z = source.receipt("d1-"+name)
        x.update(order_s=[z["inside_s"]], worker_s=[z["seconds"]], init_s=z["initialized_s"],
                 transfer=z["transfer"], decisions=z["decisions"])
        check(x["decisions"] == 25165824 and x["anchor"] == results.get("mj02",x)["anchor"],"fixed inputs")
        results[name] = x
        k = "compare-"+name
        if name not in relay.REPEAT or after.states.get(k) not in ("done","negative"):
            continue
        replay = source.receipt("d2-"+name)
        pair = after.receipt(k)
        audit = relay.compare_runs(source.top/f"runs/d1-{name}",z,source.top/f"runs/d2-{name}",replay)
        check(all(pair[k] == value for k,value in audit.items()), "repeat evidence")
        repeats[name] = audit
        x["order_s"].append(replay["inside_s"])
        x["worker_s"].append(replay["seconds"])
    for name in after.plan["jobs"]:
        if after.plan["jobs"][name]["kind"] == "recheck" and after.states[name] in ("done","negative"):
            z = after.receipt(name)
            check(z["previous_plan"] == before.h and before.states[name] == "failed", "old failure")
            fixes[name] = dict(eligible=z["eligible"], first=z["first"], evidence=signature(z["source_files"]))
    layout = None
    if after.states["compare-layout"] in ("done","negative") and {"exchange","noC"} <= results.keys():
        def normalized(name):
            p = after.item(f"runs/judge-{name}/scores-0-rows.json")
            return {(r["seed"],r["panel"]):rf_long26.normalized(r) for r in p["rows"]}
        left, right = normalized("exchange"), normalized("noC")
        check(left.keys() == right.keys() and len(left) == 72, "layout panels")
        diff = [key for key in left if left[key] != right[key]]
        x,y = results["exchange"], results["noC"]
        a,b = after.receipt("d1-exchange"),after.receipt("d1-noC")
        current = relay.compare_runs(after.top/"runs/d1-exchange", a, after.top/"runs/d1-noC", b)
        check(current["eligible"] == after.receipt("compare-layout")["eligible"], "layout comparison")
        aligned = not diff and current["eligible"] and all(repeats.get(k,{}).get("eligible") for k in ("exchange","noC"))
        def measure(d):
            c = d["costs"]
            return dict(**{k:c[k] for k in ("attempts","high","general","replayed")},
                        launches=sum(r["launches"] for r in c["tier"].values()), times=d["order_s"],
                        elapsed_with_exam=d["returned_s"], sample_s=d["phases"]["rollout_s"])
        layout = dict(exact=aligned, changed=diff, dynamic=measure(x), waves=measure(y), first=current["first"],
                      training_saving=(1-sum(x["order_s"])/sum(y["order_s"])) if aligned else None,
                      with_one_exam_saving=(1-x["returned_s"]/y["returned_s"]) if aligned else None)
    comparisons = {}
    for candidate,control in (("exchange","mj02"),("exchange","noA"),("exchange","random"),
                              ("exchange","energy"),("exchange","event"),("exchange","physical"),
                              ("exchange","periodic"),("exchange04","periodic04"),("exchange04","random04")):
        if {candidate,control} <= results.keys():
            a,b = results[candidate],results[control]
            comparisons[candidate+"-"+control] = dict(**matched(a["by_id"], b["by_id"]),
                same_batch=a["batch"] == b["batch"], common=sorted(set(a["accepted"]) & set(b["accepted"])),
                count_change=len(a["accepted"])-len(b["accepted"]),
                transfer_change=len(a["both"])-len(b["both"]))
    return dict(arms=results,rechecks=fixes,repeats=repeats,layout=layout,contrasts=comparisons,
                complete=len(results)==16 and len(repeats)==8 and len(fixes)==6,
                scope="64 new updates only, one evaluation. Original failures unchanged. No delivery ratio.",
                inputs=[before.proof(),after.proof()])


def cpu_comparison(records, groups, reference, hits, failures, n, m):
    """Mean the two paired orders per identity, then stratify by the original group."""
    methods = set.intersection(*(set(z) for z in records.values()))
    out = {}
    check(reference in methods, "reference")
    for arm in sorted(methods):
        table = {}
        for field, count in ((hits,n),(failures,m),("limits",m)):
            def get(k):
                return [[100*stats.mean(records[s,i][k][field] for i in (0,1))/count for s in group]
                        for group in groups]
            stats_by_order = [sum(records[s,i][arm][field] for group in groups for s in group) for i in (0,1)]
            table[field] = dict(by_order=stats_by_order, count=sum(stats_by_order),
                                versus_reference_pp=review.summary(get(reference),get(arm)))
        out[arm] = table
    return out


def group_rows(rec, kind, field, groups):
    records = {}
    for k,job in rec.plan["jobs"].items():
        if job["kind"] == kind and rec.states[k] == "done":
            key = (job["seed"],job["order"])
            check(key not in records, "duplicate private order")
            records[key] = rec.receipt(k)[field]
    expected = {(s,i) for g in groups for s in g for i in (0,1)}
    return records, sorted(expected-set(records))


def history(base):
    r = Record(base,"history27")
    transfer = {}
    for age in (64,256,448):
        cases = [r.receipt(k) for k,j in r.plan["jobs"].items()
                 if j["kind"] == "hold" and j["age"] == age and r.states[k]=="done"]
        if len(cases) != 8:
            continue
        transfer[age] = {}
        for target in ("energy","metric"):
            def per(name):
                return [[stats.mean(x["coverage"][target][name] for x in c["windows"]) for c in cases]]
            transfer[age][target] = {name: review.summary(per("random"), per(name))
                                    for name in ("random","event","physical","metric","energy","post")}
    groups = [list(relay.IDS)]
    results, missing = group_rows(r,"pair","results",groups)
    summary = {}
    if not missing:
        for opponent in ("random","oldenergy","energy","event","periodic"):
            summary[opponent] = cpu_comparison(results,groups,opponent,"strict","falls",60,72)
    return dict(scope="CPU. 24 paired parents. Two orders per parent. No E12 or GPU throughput.",
                validation=transfer,missing=missing,contrasts=summary,complete=not missing and len(transfer)==3,
                records=[dict(seed=k[0],order=k[1],metrics=v) for k,v in sorted(results.items())],inputs=[r.proof()])


def readout(base):
    r = Record(base,"readout27")
    groups = [list(relay.IDS)]
    results, missing = group_rows(r,"control","results",groups)
    paired = {}
    if not missing:
        for opponent in ("high","mid-last","low","energy"):
            paired[opponent] = cpu_comparison(results,groups,opponent,"strict","falls",60,72)
    gaps = {}
    for age in (64,256,448):
        tasks = [r.receipt(k) for k,j in r.plan["jobs"].items()
                 if j["kind"] == "physical" and j["age"]==age and r.states[k]=="done"]
        if len(tasks) != 24:
            continue
        gaps[age] = {}
        for sub in (20,10,5,2):
            def rows(m):
                return [x["table"][f"{sub}-{m}"] for x in tasks]
            d = {}
            for k in ("force_MAE","support","lifted","flips","terminals","value_mse","actor_sse"):
                def mean(m):
                    if k=="actor_sse":
                        return [[stats.mean(y[k] for y in z["actor"]) for z in rows(m)]]
                    return [[z[k] for z in rows(m)]]
                d[k] = review.summary(mean("last"),mean("mean"))
            d["bits_per_parent"] = tasks[0]["support_bits"]
            d["swap_shift_same_dt"] = sum(x["intervention"][str(sub)]["swap_changes"] for x in tasks)
            gaps[age][sub] = d
    return dict(scope="CPU only. Matched 0.05 ms reference for each readout; first mean, then parent resampling.",
                complete=not missing and len(gaps)==3, physics=gaps, missing=missing,contrasts=paired,inputs=[r.proof()])


def grip(base):
    from tools.rf_grip27 import BLOCKS
    r = Record(base,"grip27")
    groups = list(BLOCKS.values())
    records, missing = group_rows(r,"compare","methods",groups)
    out = {}
    if not missing:
        for v in records.values():
            for entry in v.values():
                entry.update(limits=entry["limit"])
        for opponent in ("risk","random","physical","periodic","event","high","native"):
            out[opponent] = cpu_comparison(records,groups,opponent,"total","drop",64,64)
    labels = {}
    for age in (128,384,448):
        rows = [r.receipt(k) for k,j in r.plan["jobs"].items()
                 if j["kind"] == "test" and j["age"] == age and r.states[k]=="done"]
        if len(rows)==12:
            labels[age] = {}
            for k in rows[0]["trials"][0]:
                labels[age][k] = dict(signed_coverage_by_block=[
                    stats.mean(t[k]["signed"] for x in rows if x["job"]["group"]==b for t in x["trials"])
                    for b in (1,2)], harmful=sum(t[k]["negative"] for x in rows for t in x["trials"]))
    return dict(complete=not missing and len(labels)==3, labels=labels, missing=missing, contrasts=out,
                inputs=[r.proof()],scope="Two-way fitted cohorts; conditional parent variability only. Native 1 ms, one test point.")


def palm(base):
    x = Record(base,"palm27")
    result = review.spin(x)
    baselines = {}
    for k,j in x.plan["jobs"].items():
        if j["kind"] == "select" and x.states[k] in ("done","negative"):
            r = x.receipt(k)
            baselines[j["arm"]] = dict(selected=r["selected"], admitted=r["eligible"])
            result["tests"] = r["trials"]
    groups = [f"train-{b}-independent" for b in (1,2)]
    step = {}
    for b in (1,2):
        if x.states[f"step-{b}"] == "done":
            row = x.receipt(f"step-{b}")
            step[b] = dict(confirmed=row["confirmed"], pairs=row["pairs"])
    return dict(**result, baselines=baselines, step=step, inputs=[x.proof()],
                complete=all(k in result["arms"] for k in groups), scope="Native hand criterion. Four deliveries.")


def route(base):
    rec = Record(base,"route27")
    items = {}
    for k,job in rec.plan["jobs"].items():
        if rec.states[k] not in ("done","negative"):
            continue
        row = rec.receipt(k)
        if job["kind"]=="probe":
            entries = row["costs"]
            actual = {}
            for tier in ("2","10"):
                stats_ = [a["tier"][tier] for a in entries]
                actual[tier] = {n:sum(m.get(n,0) for m in stats_) for n in
                                ("launches","requested","base_launches","padding","large_batches")}
                if "slots" not in stats_[0]:
                    actual[tier]["padding"] = sum(t["launches"]*t["capacity"]-t["requested"] for t in stats_)
            items[k] = dict(loop_s=row["loop_s"], inside_s=row["inside_s"], warnings=row["warnings"],
                            attempts=sum(m["attempts"] for m in entries), tier=actual, phases=row["phases"])
        elif job["kind"]=="physics":
            z = row["records"][job["version"]]
            items[k] = {q:z[q] for q in ("repeat","fallback","same_step","half_step","warning_actions")}
            items[k].update(eligible=row["eligible"],same_profile=row["same_profile"])
        elif job["kind"]=="reference":
            items[k] = row["readout"]
        elif job["kind"] in ("identity","selection"):
            items[k] = {name:value for name,value in row.items() if name not in ("job","started","ended")}
    return dict(complete=rec.states["selection"]=="done", inputs=[rec.proof()], results=items,
                scope="Tolerance changes are approximate even if launch counts and work decline.")


def budget(base):
    r = Record(base,"budget27")
    out = {}
    for k,j in r.plan["jobs"].items():
        if r.states[k] not in ("done","negative"):
            continue
        z = r.receipt(k)
        if j["kind"]=="price":
            out[k] = dict(decision=z["decision"],counts=z["options"],rollout_costs_s=z["costs"],route=z["route"],
                          process_s=z["seconds"])
        if j["kind"] in ("admission","verify"):
            out[k] = {q:v for q,v in z.items() if q not in ("job","plan","started","ended")}
        if j["kind"]=="pilot":
            out[k] = {q:z[q] for q in ("layout","work","train_s","inside_s","initialized_s","high",
                                       "warnings","selector_ms","requested_steps","replays","route","phases")}
            tape = r.item(f"runs/{k}/trace.json")
            check(z["trace"] == r.files[f"runs/{k}/trace.json"]["sha256"], "quota evidence")
            out[k]["quotas"] = dict(Counter(q for x in tape["costs"] for q in x.get("quota",[])))
    return dict(complete=r.states["admission"] in ("done","negative"),results=out,inputs=[r.proof()],
                scope="Development timing and identity tests. No external policy credit.")


def outcome(base, name, arm, validator=True):
    r = Record(base,name)
    key = arm+"-report"
    if r.states.get(key) not in ("done","negative"):
        return dict(available=False, reason=r.states.get(key,"absent"), inputs=[r.proof()])
    training = r.receipt(arm)
    z = r.receipt(key)
    ids = training["job"]["seeds"]
    check(ids == list(relay.IDS) and len(ids)==24 and training["work"] == 201326592, "same work")
    rows,clock,previous = {},{}, 0.
    for u in STEPS:
        k = f"{arm}-u{u}"
        q = r.receipt(k)
        check(q["job"]["step"] == u and q["job"]["source"] == arm and q["mode"] == "captured","judge binding")
        rows[u] = {x["seed"]: x for x in q["rows"]}
        check(set(rows[u]) == set(ids), "coverage")
        if name=="full27":
            digest,filename,returned = q["raw"],"scores-rows.json",q["returned"]
        else:
            metadata, = q["recorded"]
            digest,filename,returned = metadata["raw"],"group0-rows.json",metadata["returned"]
        if validator:
            review.raw_panel(r,k,filename,digest,q["rows"])
        for s in ids:
            xx = rows[u][s]
            check(xx["checkpoint"] == training["checkpoints"][str(s)][str(u)] and xx["update"]==u,"checkpoint")
            elapsed = q["clock"][str(s)]
            check(elapsed == returned-training["started_worker"] and elapsed > previous, "clock")
            clock[u,s] = elapsed
        previous = max(clock.values())
    current = timeline(rows,clock)
    check(signature(current) == signature({k:z[k] for k in current}), "qualification timeline")
    delivered = sorted(sec for step,sec in current["confirmations"].values())
    t6 = delivered[DENOMINATOR-1] if len(delivered)>=DENOMINATOR else None
    check(len(delivered)==z["n"] and previous==z["wall_s"], "return counts")
    if z["eligible"] and "t6" in z:
        check(z["t6"] == t6, "sixth")
    final = review.scores(list(rows[512].values()))
    per = {str(seed):[x["strict"], x["fall"]] for seed,x in rows[512].items()}
    details = {}
    if name == "full27":
        tape = r.item(f"runs/{arm}/trace.json")
        check(training["trace"] == r.files[f"runs/{arm}/trace.json"]["sha256"], "private tape")
        counts = Counter(q for x in tape["costs"] for q in x.get("quota",[]))
        check(len(tape["trajectory"]) == 24 and all(len(q) == 512 for q in tape["trajectory"].values()),
              "private updates")
        if arm=="priced":
            check(sum(counts.values()) == 24*512 and sum(q*n for q,n in counts.items())*32 == training["high"],
                  "private high-precision world-actions")
        details = dict(quotas=dict(counts), cost=training["calibration"], route=training["route"],
                       high=training["high"], requested_steps=training["requested_steps"],
                       actual_replays=training["replays"], pilot_first=training["pilot_first"],
                       selector_ms=training["selector_ms"], transfer=training["transfer"])
    else:
        details = dict(original_matches=z["matched"], first=training["first"],
                       warning_actions=sum(training["warning_actions"].values()) if "warning_actions" in training
                       else sum(q["warned"] for q in training["safety"].values()))
    return dict(available=True, reproducible=z["eligible"], form=arm, n=len(delivered), retained=current["retained"],
                history=current["history"], first_pass=current["first"], confirmed=current["confirmations"],
                target=DENOMINATOR, t6=t6, t_by_k=delivered, train_s=z["train_s"], exam_s=z["judge_s"],
                full_s=z["wall_s"], policies_per_h=z["rate"], control=final, by_id=per, inputs=[r.proof()],
                details=details, work=training["work"], decisions_per_s=training["work"]/z["train_s"])


def compare_outcomes(ref, test):
    if not ref["available"] or not test["available"]:
        return dict(speed_credit=None, reason="absent arm or incomplete evaluation")
    check(ref["work"]==test["work"] and ref["target"]==test["target"]==DENOMINATOR, "same workload")
    a,b = ref["control"], test["control"]
    quality = dict(strict=100*(b["strict"]-a["strict"]) >= -2*960*24,
                   fall=b["fall"] <= a["fall"], confirmed=test["n"]>=ref["n"],
                   no_limit=b["joint_limit"]==0,no_nonfinite=b["nonfinite"]==0)
    failures = [k for k,x in quality.items() if not x]
    if not ref["reproducible"] or not test["reproducible"]:
        failures.append("identity")
    raw_ratio = None
    if ref["t6"] is None or test["t6"] is None:
        failures.append("missing sixth")
    else:
        raw_ratio = ref["t6"]/test["t6"]
    return dict(guards=quality, failed=failures, descriptive_ratio=raw_ratio,
                speed_credit=None if failures else raw_ratio,
                saving_if_qualified=None if failures else 1-test["t6"]/ref["t6"],
                rate_ratio=test["policies_per_h"]/ref["policies_per_h"] if ref["n"] else None,
                training_ratio=ref["train_s"]/test["train_s"], per_id=matched(test["by_id"],ref["by_id"]))


def delivery(base, include_solo):
    cases = dict(B1=outcome(base,"anchor27","B1"), fixed=outcome(base,"long26","graph-2-2"),
                 joint=outcome(base,"full27","priced"), periodic=outcome(base,"full27","periodic"))
    if include_solo:
        cases["B0"] = outcome(base,"single27","B0")
    contrasts = {k:compare_outcomes(ref,cases["joint"]) for k,ref in cases.items() if k!="joint"}
    additional = dict(fixed_vs_v3=compare_outcomes(cases["B1"],cases["fixed"]),
                      periodic_vs_v3=compare_outcomes(cases["B1"],cases["periodic"]))
    if include_solo:
        additional["V3_vs_solo"] = compare_outcomes(cases["B0"],cases["B1"])
    # A development comparison is a conditional observation. No full B2 was frozen for confirmation.
    cost = {}
    if cases["joint"]["available"]:
        run = cases["joint"]
        source = run["details"]["cost"]
        if source:
            cold = source["calibration_span_s"]+source["gpu_price_span_s"]+source["table_s"]
            cost.update(prior_span_sum_s=cold, amortized_sensitivity={}, excluded_setup=True)
            for n in (1,2,5,10,50):
                cost["amortized_sensitivity"][str(n)] = {}
                for k, comparison in contrasts.items():
                    ratio = None
                    if comparison.get("speed_credit") is not None:
                        ratio = cases[k]["t6"]/(run["t6"]+cold/n)
                    cost["amortized_sensitivity"][str(n)][k] = ratio
    return dict(complete=all(v["available"] for v in cases.values()), cases=cases, controls=additional,
                versus_joint=contrasts, calibration=cost, formal_speedup=None,
                scope="K=6, one previously seen Go2 cohort. Costs are warm measurements. Calibration spans, not a measured cold run. No frozen B2.")


def anchor(base):
    x = outcome(base,"anchor27","B1")
    return dict(complete=x["available"],trial=x)


ANALYSES = {"joint64":repaired, "native":history, "hand":palm, "force":readout, "kernels":route,
            "handvalue":grip, "v3":anchor, "cost":budget, "joined":lambda base:delivery(base,False),
            "delivery":lambda base:delivery(base,True)}


def summary_text(name,d):
    if name not in ("joined","delivery"):
        return ""
    lines = ["# 同一名单的合格交付复算", "", "Go2 开发区组，24 份训练，交付六份。每个身份只计第一次连续确认。",
             "时间单位为秒。以下为已有模型条件下的测量，初次标定开销另列。", "",
             "| 方法 | 连续 | 保持 | 末轮严格 / 23040 | 跌倒 / 27648 | 训练 | 交六份 | 全评完成 | 份 / GPU 小时 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    names = dict(B0="独立 B0",B1="固定 V3 B1",fixed="0.2 ms 固定图",joint="联合候选",periodic="周期")
    def val(v):
        return "NA" if v is None else f"{v:.3f}"
    for k in ("B0","B1","fixed","periodic","joint"):
        if k not in d["cases"]:
            continue
        r = d["cases"][k]
        if not r["available"]:
            lines.append(f"| {names[k]} | NA | NA | NA | NA | NA | NA | NA | NA |")
            continue
        z = r["control"]
        lines.append(f"| {names[k]} | {r['n']} | {r['retained']} | {z['strict']} | {z['fall']} | {val(r['train_s'])} | {val(r['t6'])} | {val(r['full_s'])} | {val(r['policies_per_h'])} |")
    lines.extend(["","## 相对各基准的开发比较",""])
    issues = dict(strict="严格成功率",fall="跌倒",confirmed="连续人数",no_limit="越限",
                  no_nonfinite="非有限",identity="复现",**{"missing sixth":"未交齐六份"})
    for key,row in d["versus_joint"].items():
        if row["speed_credit"] is None:
            reason = "、".join(issues[x] for x in row.get("failed",[])) or "结果不全"
            lines.append(f"- 相对{names[key]}的同质量比为 NA。需核对{reason}。")
        else:
            lines.append(f"- 相对{names[key]}交六份的时间比为 {val(row['speed_credit'])} 倍，节时 {100*row['saving_if_qualified']:.2f}%。")
    lines.extend(["","速度比取对手交六份用时除以候选。开发名单已经使用过，只有一个计时块，B2 未冻结。不能给正式十倍或 15% 验收结论。"])
    if d["calibration"]:
        lines.append("CPU 标注和拟合、GPU 价格标定与建表的历史跨度合计 "+val(d["calibration"]["prior_span_sum_s"])+" 秒。该敏感性未计全部构建和先导，不能替代首次独占计时。")
    return "\n".join(lines)+"\n"


def jobs(root):
    dependencies = dict(zip(ANALYSES,NAMES,strict=True))
    out = {}
    for key,name in dependencies.items():
        reg = stamp(name)
        check(sha(root.parent/name/"plan.json") == reg["plan"], "upstream drift")
        out[key] = dict(kind="report", analysis=key, cpu=True, python="py42", source=name,
                        hold=[f"../{name}/lanes-complete.json#plan","==",reg["plan"]])
    return out


def measure(root,folder,job):
    key = job["analysis"]
    results = ANALYSES[key](root.parent)
    human = summary_text(key, results)
    if human:
        (folder/"delivery.txt").write_text(human,encoding="utf8")
    return dict(eligible=bool(results["complete"]), report=results)


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", choices=ANALYSES)
    p.add_argument("directory",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    result = ANALYSES[a.name](a.directory)
    with a.output.open("x", encoding="utf8", newline="\n") as f:
        json.dump(result, f, sort_keys=True, allow_nan=False)
        f.write("\n")
    print(summary_text(a.name,result) or f"{a.name} {result['complete']}")
