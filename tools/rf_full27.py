"""Go2 equal-work development run, including real preemption, native private budgets and full E12."""
from __future__ import annotations

from pathlib import Path
import shutil
import time
from unittest.mock import patch

from tools import rf_budget27 as joined, rf_long26, rf_anchor27 as reference
from tools.rf_pool import check, read, sha
from tools.rf_reconcile26 import STEPS, score, timeline

ROOT = Path(__file__).resolve().parents[1]
BUDGET = "f2a1b71b382bc1c7a88c71eba138096a74c5699a380ae7f4ae8c80055dd94852"
ROSTER = tuple(reference.IDS)
K = reference.K
ARMS = {"priced": "dynamic", "periodic": "direct"}
SHARED_FILES = ("robofidelity/checked26.py","robofidelity/graph26.py","robofidelity/relay26.py",
                "robofidelity/budget27.py","robofidelity/router27.py","robofidelity/residual26.py",
                "tools/rf_budget27.py","tools/rf_relay26.py","tools/rf_wide.py","tools/rf_graph26.py",
                "tools/rf_e26.py","tools/rf_wide_eval.py","tools/rf_six_evaluate.py")


def design():
    gate = ["../budget27/lanes-complete.json#plan", "==", BUDGET]
    jobs = {"compile": dict(kind="source", cpu=True, hold=gate)}
    after = []
    for arm, layout in ARMS.items():
        jobs["gate-"+arm] = dict(kind="gate", arm=arm, cpu=True, needs=["compile"])
        jobs[arm] = dict(kind="train", arm=arm, layout=layout, seeds=list(ROSTER), updates=512,
                         steps=list(STEPS), decision_ms=20, worlds=512, needs=["gate-"+arm], after=after)
        exams = []
        for u in STEPS:
            k = f"{arm}-u{u}"
            jobs[k] = dict(kind="judge", source=arm, step=u, python="py40", needs=[arm])
            exams.append(k)
        jobs[arm+"-report"] = dict(kind="report", source=arm, cpu=True, target=K, needs=[arm, *exams])
        after = [arm+"-report"]
    jobs["contrast"] = dict(kind="contrast", cpu=True, after=list(jobs))
    return jobs


def jobs(root):
    top = root.parent/"budget27"
    check(sha(top/"plan.json") == BUDGET, "budget identity")
    for path in SHARED_FILES:
        check(sha(ROOT/path) == sha(top/"repo"/path), "changed numerical source "+path)
    reference.validate(root)
    return design()


def earlier(top, k):
    rec = read(top/f"receipts/{k}.json")
    check(rec["id"] == k and rec["plan"] == BUDGET and rec["eligible"] and
          read(top/"lanes-complete.json")["states"][k] == "done", "upstream not signed")
    return rec


def import_ready(root, folder):
    top = root.parent/"budget27"
    end = read(top/"lanes-complete.json")
    check(sha(top/"plan.json") == end["plan"] == BUDGET, "upstream")
    if end["states"]["compile"] != "done" or end["states"]["admission"] not in ("done", "negative"):
        return dict(eligible=False, reason="no kernel or measured short comparison")
    lib = top/"runs/compile/guarded.so"
    original = earlier(top, "compile")
    check(sha(lib) == original["binary"], "upstream library")
    target = folder/"guarded.so"
    shutil.copyfile(lib,target)
    check(sha(target) == original["binary"], "kernel copy")
    review = read(top/"receipts/admission.json")
    check(review["plan"] == BUDGET and review["id"] == "admission" and
          review["eligible"] == (end["states"]["admission"] == "done"), "decision")
    data, costs = None, {}
    if review["eligible"]:
        record = earlier(top, "table")
        data = record["data"]
        costs = {k:record[k] for k in ("calibration_process_s", "calibration_span_s")}
        prices = [earlier(top, f"price-{u}") for u in joined.budget.AGES]
        costs["gpu_price_process_s"] = sum(v["seconds"] for v in prices)
        costs["gpu_price_span_s"] = max(v["ended"] for v in prices)-min(v["started"] for v in prices)
        costs["table_s"] = record["seconds"]
    return dict(eligible=True, route=original["route"], binary=original["binary"],
                admission=review["eligible"], tested=review["tested"], data=data, costs=costs,
                verified_budget=sha(top/"receipts/admission.json"))


def ready(row, arm):
    if arm == "priced":
        return row["admission"]
    check(arm == "periodic", "control")
    ref, candidate = (row["tested"].get(k) for k in ("stock", "periodic"))
    return bool(ref and candidate and ref["eligible"] and candidate["eligible"] and
                all(x < .97*y for x,y in zip(candidate["inside_pair_s"], ref["inside_pair_s"], strict=True)))


def train(root, folder, job):
    source = read(root/"receipts/compile.json")
    data = joined.decode(source) if job["arm"] == "priced" else None
    rec = joined.train(root, folder, job, layout=job["layout"], route=source["route"], table=data)
    tracer = joined.relay.tracefile(folder, rec)
    early = {k: v[:12] for k,v in tracer.items()}
    top = root.parent/"budget27"
    mismatches = []
    for b in (1, 2):
        k = f"short-{b}-"+job["arm"]
        pilot = earlier(top,k)
        ref = joined.relay.tracefile(top/"runs"/k, pilot)
        mismatches.append(joined.relay.mismatch(ref,early))
    return dict(rec, pilot_first=mismatches, exact_prefix=not any(mismatches),
                calibration=source["costs"] if data else {}, scope="Full 512 updates. Checkpoints and actual private precision are bound by physics.json.")


def judge(root, folder, job):
    from tools import rf_e26, rf_worker23, rf_wide_eval
    name, u = job["source"], job["step"]
    tr = read(root/f"receipts/{name}.json")
    base = root/"runs"/name
    check(tr["physics"] == sha(base/"physics.json") and sha(base/"trace.json") ==
          tr["trace"] == read(base/"physics.json")["assignments"], "mixed physics binding")
    check(rf_long26.evaluation_mode(root) == "captured", "E12 mode")
    pairs = [(s,u) for s in ROSTER]
    path = folder/"scores.json"
    tic = time.perf_counter()
    with patch.object(rf_worker23,"policies",rf_wide_eval.policies):
        rf_e26.process(base/"workers",path,pairs,"captured")
    end = time.time()
    r = read(path)
    raw = folder/"scores-rows.json"
    check(r["judge"] == rf_wide_eval.PIN and sha(raw) == r["raw"] and r["mjwarp"] == "4.0.0" and
          r["physics_ms"] == .2, "E12 contract")
    panel = read(raw)
    check(len(panel["rows"]) == 72 and panel["physics_steps"] == 27648*60000 and
          rf_wide_eval.reduce(panel) == r["rows"], "all scenes")
    check(sorted((x["seed"],x["update"]) for x in r["rows"]) == pairs, "roster")
    for row in r["rows"]:
        s = str(row["seed"])
        cp = tr["snapshots"][s][str(u)]
        score(row)
        check(row["checkpoint"] == cp["sha256"] == tr["checkpoints"][s][str(u)] and
              row["actor"] == cp["actor"], "weight")
    return dict(eligible=True, rows=r["rows"], clock={str(s):end-tr["started_worker"] for s in ROSTER},
                judge_s=time.perf_counter()-tic, returned=end, loop_s=r["loop_s"], raw=r["raw"],
                score_sha256=sha(path), mode="captured")


def report(root, job):
    tr = read(root/f"receipts/{job['source']}.json")
    panels = [read(root/f"receipts/{k}.json") for k in job["needs"][1:]]
    check([r["job"]["step"] for r in panels] == list(STEPS) and len(set(
        r["returned"] for r in panels)) == 8, "all tests")
    check(all(a["returned"] < b["returned"] for a,b in zip(panels,panels[1:])), "return order")
    rows = {r["job"]["step"]:{q["seed"]: q for q in r["rows"]} for r in panels}
    clocks = {(r["job"]["step"],int(s)): c for r in panels for s,c in r["clock"].items()}
    check(all(tr["train_s"] <= c for c in clocks.values()), "train before independent examination")
    curve = timeline(rows,clocks)
    hits = sorted(v for _,v in curve["confirmations"].values())
    wall = max(clocks.values())
    return dict(eligible=tr["exact_prefix"], **curve, n=len(hits), deliveries=hits, wall_s=wall,
                t6=hits[K-1] if len(hits) >= K else None, target=K, rate=3600*len(hits)/wall,
                final=rows[512], train_s=tr["train_s"], judge_s=sum(r["judge_s"] for r in panels),
                calibration=tr["calibration"], pilot_first=tr["pilot_first"], high=tr["high"],
                work=tr["work"], replays=tr["replays"], route=tr["route"])


def contrast(root, job):
    """Controls may fail to qualify. A missing arm or target never yields a ratio."""
    metrics = {}
    for arm in ARMS:
        k = arm+"-report"
        state = read(root/f"state/{k}.json")["state"]
        if state in ("done","negative"):
            row = read(root/f"receipts/{k}.json")
            metrics[arm] = {i:row[i] for i in ("n","retained","t6","wall_s","rate","train_s","judge_s","eligible")}
            metrics[arm].update({field:sum(r[field] for r in row["final"].values())
                                 for field in ("strict","fall","joint_limit","nonfinite")})
    return dict(eligible=True, measured=metrics, states={k:read(root/f"state/{k}.json")["state"]
                for k in job["after"]}, scope="One development block. No promotion or official acceptance.")


def measure(root, folder, job):
    kind = job["kind"]
    if kind == "source":
        return import_ready(root, folder)
    if kind == "gate":
        rec = read(root/"receipts/compile.json")
        return dict(eligible=ready(rec, job["arm"]), origin=BUDGET, arm=job["arm"])
    if kind == "train":
        return train(root, folder, job)
    if kind == "judge":
        return judge(root, folder, job)
    if kind == "report":
        return report(root, job)
    check(kind == "contrast", "unknown job")
    return contrast(root, job)
