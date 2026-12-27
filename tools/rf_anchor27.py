"""V3 delivery denominator. No pooling in B0. One fixed full-roster V3 comparator in B1."""
from __future__ import annotations

from pathlib import Path
import json
import subprocess
import sys
import time

from tools import rf_long26, rf_report23
from tools.rf_pool import read, sha, check
from tools.rf_reconcile26 import GPU, STEPS

ROOT = Path(__file__).resolve().parents[1]
IDS = tuple(range(2319025, 2319049))
K = 6
ORDER = "3b7f9a5b7571ae1a57a3caa7465225c572c93d6620762ed2a0474aa4b19b7574"
ANCHOR = "b2-v8"


def waves(mode):
    check(mode in ("B0", "B1", "V24"), "baseline")
    if mode == "V24":
        return [[list(IDS)]]
    if mode == "B1":
        return [[list(IDS[i:i+8]) for i in range(0, 24, 8)]]
    return [[[s] for s in IDS[i:i+4]] for i in range(0, 24, 4)]


def design(mode):
    roster = waves(mode)
    d = {mode: dict(kind="v3", python="py40", seeds=list(IDS), waves=roster,
                    updates=512, worlds=512, anchor=ANCHOR, layout=mode, target=K)}
    tests = []
    for u in STEPS:
        name = f"{mode}-u{u}"
        tests.append(name)
        d[name] = dict(kind="judge", python="py40", source=mode, step=u, needs=[mode])
    d[mode+"-report"] = dict(kind="report", cpu=True, python="py40", source=mode, needs=[mode, *tests])
    return d


def validate(root):
    past = root.parent/"long23"
    check(sha(past/"plan.json") == GPU == read(past/"lanes-complete.json")["plan"], "priors")
    current = read(past/f"receipts/{ANCHOR}.json")
    ref = read(past/f"audit/{ANCHOR}.json")
    check(current["job"]["seeds"] == list(IDS) and current["job"]["width"] == 8 and
          current["verified"] and current["plan"] == GPU and
          ref["receipt"] == sha(past/f"receipts/{ANCHOR}.json"), "previous roster")
    check(rf_long26.evaluation_mode(root) == "captured", "common E12 not available")
    files = read(past/"plan.json")["pins"]
    for name, h in files.items():
        if name in ("tools/rf_worker23.py", "tools/rf_six_train.py", "tools/rf_six_evaluate.py",
                    "scripts/p08/v3_many.py", "scripts/p07/gait.py", "robofidelity/six.py"):
            check(sha(ROOT/name) == h, "V3 code changed "+name)
    return ref["models"]


def jobs(root):
    check(sha(root.parent/"route27/plan.json") == ORDER, "device handoff")
    validate(root)
    return design("B1")


def trace(work, ref, groups):
    """Read all actual hardware logs. A numerical first difference does not suppress external scoring."""
    from tools.rf_cross_bench import signature
    first, checkpoints, flags, details = {}, {}, {}, []
    for i, seeds in enumerate(groups):
        p = work/f"p{i}"
        c = read(p/"complete.json")
        check(c["updates"] == 512 and c["seeds"] == seeds and c["method"] == "high" and
              c["worlds"] == 512*len(seeds) and c["run_sha"] == sha(p/"run.json")
              and c["blocks_sha"] == sha(p/"blocks.jsonl"), "V3 worker")
        b = [json.loads(line) for line in (p/"blocks.jsonl").read_bytes().splitlines()]
        check(len(b) == 512 and all(x["update"] == i and x["physics_per_lane"] == i*16384*100
                                    for i, x in enumerate(b, 1)), "V3 workload")
        details.append(dict(seeds=seeds, loop_s=c["loop_s"], full_s=c["full_s"], peak_torch_mib=c["peak_cuda_mib"],
                            complete=sha(p/"complete.json"), blocks=c["blocks_sha"]))
        for seed in map(str, seeds):
            path = p/seed
            start, end = read(path/"start.json"), read(path/"result.json")
            src = ref[seed]
            check(seed not in checkpoints and start["initial_sha256"] == src["initial"] and
                  start["schedule_sha256"] == src["schedule"] and int(seed) == start["seed"] == end["seed"] and
                  end["training_complete"] and end["optimizer_steps"] == 16384, "identity")
            check(c["log_sha"][seed] == sha(path/"progress.jsonl"), "progress evidence")
            log = [json.loads(line) for line in (path/"progress.jsonl").read_bytes().splitlines()]
            check(len(log) == len(src["trace"]) == 512, "step coverage")
            checkpoints[seed] = {}
            flags[seed] = sum(x["counts"]["warn_any"] for x in log)
            for u, row in enumerate(log, 1):
                check(row["update"] == u and row["optimizer_steps"] == u*32, "private update")
                received = rf_report23.digest({k: row[k] for k in rf_report23.FIELDS})
                if received != src["trace"][u-1]:
                    first.setdefault(seed, dict(field="progress", step=u, expected=src["trace"][u-1], actual=received))
                if u in STEPS:
                    ck = path/f"update-{u:06d}.pt"
                    h = sha(ck)
                    check(h == b[u-1]["checkpoint"][seed] == row["checkpoint"]["sha256"], "checkpoint")
                    checkpoints[seed][str(u)] = h
                    actual = signature(ck)
                    expected = src["snapshots"][str(u)]
                    check(actual.keys() == expected.keys() and len(actual) == 9, "snapshot fields")
                    for k in sorted(actual):
                        if expected[k] != actual[k]:
                            first.setdefault(seed, dict(field=k, step=u, expected=expected[k], actual=actual[k]))
    check(set(checkpoints) == set(map(str, IDS)), "all 24 identities")
    return dict(first=first, exact=not first, workers=details, checkpoints=checkpoints, warning_actions=flags)


def train(root, folder, job):
    spec = job["waves"]
    check(spec == waves(job["layout"]) and job["seeds"] == list(IDS), "layout")
    ref = validate(root)
    out = folder/"workers"
    out.mkdir()
    start_wall = time.time()
    start = time.perf_counter()
    records = []
    groups = []
    for wave in spec:
        procs = []
        begin = time.perf_counter()
        try:
            for seeds in wave:
                prefix = "p"+str(len(groups))
                groups.append(seeds)
                cmd = [sys.executable, "-B", "-u", ROOT/"tools/rf_worker23.py", "train",
                       out/prefix, "v3", ".2", "512", *seeds]
                with (out/(prefix+".txt")).open("xb") as log:
                    procs.append(subprocess.Popen(list(map(str, cmd)), cwd=folder, stdout=log,
                                                  stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL))
        finally:
            code = [p.wait() for p in procs]
        check(len(procs) == len(wave) and not any(code), "V3 child failed, see its worker text")
        now = time.perf_counter()
        records.append(dict(order=wave, start=begin-start, finish=now-start, wall_s=now-begin))
        print(job["layout"], len(records), len(groups), round(now-start, 2), flush=True)
    train_s = time.perf_counter()-start
    audit = trace(out, ref, groups)
    return dict(eligible=True, **audit, same_physics=True, started_worker=start_wall, train_s=train_s,
                work=24*512*512*32, groups=records, verification_s=time.perf_counter()-start-train_s)


def measure(root, folder, job):
    if job["kind"] == "v3":
        return train(root, folder, job)
    if job["kind"] == "judge":
        return rf_long26.judge(root, folder, job)
    check(job["kind"] == "report", "job")
    details = rf_long26.summarize(root, job)
    valid = details["eligible"] and details["n"] >= K
    return dict(**details, target=K, t6=details["deliveries"][K-1] if valid else None,
                work=24*512*32*512)
