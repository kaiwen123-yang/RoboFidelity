"""Compare independent workers to shared hand simulation, including a private-state exchange."""
from __future__ import annotations

import concurrent.futures
import math
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"scripts"), str(ROOT/"tools")]
from tools.rf_pool import check, read, write, sha
from tools.rf_reconcile26 import signature

PARENT = "c17e130118c13c50a5aab440ce02dbae853a84883a60a043ee3df379c46bd278"
RELAY = "d01fa2e854179747a9b9e9a2a47d09e9da628eab87e05d290e6f4d1cda319f3a"
PANELS = (2687801, 2698102)
POINTS = (128, 256, 384, 448, 512)
PILOT = (2693101, 2693121)
FULL = (2693201, 2693221)
INDEPENDENT = ("solo1", "solo2", "solo3", "solo6")
SHARED = ("pool2", "pool3", "pool6")
MODES = (*INDEPENDENT, *SHARED, "swap4")
ARMS = ("independent", "shared", "dynamic")
MS = 5
K = 4


def layout(mode, seeds):
    check(mode in MODES and len(seeds) == len(set(seeds)) == 6, "layout")
    if mode == "swap4":
        return [[list(seeds)]]
    width = int(mode[-1])
    if mode in INDEPENDENT:
        return [[[s] for s in seeds[i:i+width]] for i in range(0, 6, width)]
    return [[list(seeds[i:i+width])] for i in range(0, 6, width)]


def design():
    d = {"evidence": dict(kind="parent", cpu=True, hold=["../handgpu26/lanes-complete.json#plan", "==", PARENT])}
    pilot = []
    for block, seed in enumerate(PILOT, 1):
        for mode in (MODES if block == 1 else MODES[::-1]):
            k = f"probe-{block}-{mode}"
            d[k] = dict(kind="probe", block=block, mode=mode, seeds=list(range(seed, seed+6)),
                        updates=16, ms=MS, needs=["evidence"])
            pilot.append(k)
    for arm in ARMS:
        d["select-"+arm] = dict(kind="select", arm=arm, cpu=True, after=pilot, needs=["evidence"])
    for b, seed in enumerate(FULL, 1):
        for arm in (ARMS if b == 1 else ARMS[::-1]):
            key = f"train-{b}-{arm}"
            d[key] = dict(kind="full", arm=arm, block=b, seeds=list(range(seed, seed+6)), ms=MS, updates=512,
                          points=list(POINTS), panels=list(PANELS), needs=["select-"+arm])
        for arm in ARMS[1:]:
            d[f"compare-{b}-{arm}"] = dict(kind="comparison", arm=arm, cpu=True, block=b,
                                           needs=[f"train-{b}-independent", f"train-{b}-{arm}"])
    return d


def jobs(root):
    check(sha(root.parent/"handgpu26/plan.json") == PARENT and
          sha(root.parent/"relay26/plan.json") == RELAY, "D54 cohort")
    return design()


def qualified(summaries):
    """The development threshold is for six independent hand learners, never a Go2 threshold."""
    check(len(summaries) == 2 and [z["scenario"] for z in summaries] == list(PANELS), "both panels")
    check(all(z["n"] == 32 and 0 <= z["success"] <= 32 and z["judge_ms"] == 1. and
              z["task"] == "spin" and z["control_ms"] == 50 and z["commands"] == 100 and
              0 <= z["limit"] <= 32 and 0 <= z["drop"] <= 32 for z in summaries), "panel contract")
    return (sum(z["success"] for z in summaries) >= 56 and min(z["success"] for z in summaries) >= 26 and
            sum(z["drop"] for z in summaries) <= 1 and not any(z["limit"] for z in summaries))


def validate_panel(row):
    x = row["per_case"]
    check(all(len(v) == 32 for v in x.values()), "scene denominator")
    for i in range(32):
        ok = (not x["drop"][i] and x["hold"][i] >= 10 and not x["limited"][i] and
              x["support_yaw"][i] >= math.pi and x["tip_changes"][i] >= 2)
        check(bool(ok) == x["qualified"][i], "per-scene verdict")
    check((sum(x["qualified"]), sum(x["limited"]), sum(x["drop"])) ==
          (row["success"], row["limit"], row["drop"]), "summary")


def inspect_parent(root):
    src = root.parent/"handgpu26"
    terminal = read(src/"lanes-complete.json")
    check(terminal["plan"] == PARENT == sha(src/"plan.json"), "hand source")
    for name in ("tools/rf_dex26.py", "robofidelity/dex26.py", "robofidelity/hand_gpu26.py",
                 "robofidelity/platform26.py"):
        check(sha(src/"repo"/name) == sha(ROOT/name), "changed hand protocol")
    records = {}
    for key in ("physics-5", "u1-spin-motion-5", "u2-spin-motion-5",
                "native-u1-spin-motion-5", "native-u2-spin-motion-5"):
        r = read(src/"receipts"/(key+".json"))
        check(r["id"] == key and terminal["states"][key] == "done" and r["eligible"] and
              r["plan"] == PARENT, "unverified source")
        if key.startswith("native"):
            scores = r["scores"]["512"]
            for row in scores:
                validate_panel(row)
            records[key] = dict(success=sum(z["success"] for z in scores), qualifies=qualified(scores))
    # At least one previous trained controller must pass the new endpoint rule. All new
    # policies and all competing runs are then evaluated regardless of their achieved scores.
    return dict(eligible=any(v["qualifies"] for v in records.values()), baseline=records, plan_reference=PARENT)


def identity(a, b):
    check(set(a) == set(b) and len(a) == 6, "paired identities")
    failures = []
    for s in sorted(a):
        x, y = a[s], b[s]
        check(len(x["progress"]) == len(y["progress"]) and
              x["evidence"].keys() == y["evidence"].keys() and
              x["saved"].keys() == y["saved"].keys(), "same checkpoints")
        if x["initial"] != y["initial"]:
            failures.append((0, s, "initial"))
        for u, (p, q) in enumerate(zip(x["progress"], y["progress"], strict=True), 1):
            if p != q:
                failures.append((u, s, "training"))
            if str(u) in x["evidence"]:
                ex, ey = x["evidence"][str(u)], y["evidence"][str(u)]
                check(set(ex) == set(ey) == {"model", "adam", "rng", "task", "plant", "trajectory"}, "proof")
                failures.extend((u, s, k) for k in sorted(ex) if ex[k] != ey[k])
            if str(u) in x["saved"] and x["saved"][str(u)]["actor"] != y["saved"][str(u)]["actor"]:
                failures.append((u, s, "actor"))
        if x["warnings"] != y["warnings"]:
            failures.append((len(x["progress"]), s, "warnings"))
    return dict(first=min(failures) if failures else None, differences=len(failures),
                affected=sorted({s for u, s, k in failures}))


def training(path, job, mode, *, worker=None, layouts=layout):
    """One timing owner. Independent processes share a single card only inside the reference arm."""
    start = time.perf_counter()
    clock = time.time()
    seeds, updates = job["seeds"], job["updates"]
    runs, observations, costs, files = {}, {}, [], {}
    samples = 0
    waves = layouts(mode, seeds)
    workers = 0
    for wave in waves:
        procs = []
        launch = time.perf_counter()
        try:
            for keys in wave:
                name = f"p{workers}"
                workers += 1
                folder = path/name
                folder.mkdir()
                cmd = [sys.executable, "-B", "-u", str(worker or Path(__file__)), "worker", str(folder),
                       str(updates), mode, *map(str, keys)]
                with (folder/"worker.txt").open("xb") as log:
                    procs.append((name, keys, subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)))
        finally:
            codes = [proc.wait() for _, _, proc in procs]
        duration = time.perf_counter()-launch
        check(len(codes) == len(wave) and not any(codes), "worker error, see retained worker.txt")
        wall = []
        for name, keys, _ in procs:
            f = path/name/"done.json"
            data = read(f)
            check(data["updates"] == updates and data["keys"] == keys and data["ms"] == job["ms"], "job identity")
            n = data["width"]
            check(n == (4 if mode.removesuffix("g") == "swap4" else len(keys)), "active learners")
            for s in keys:
                key = str(s)
                z = data["records"][key]
                check(key not in observations and len(z["progress"]) == updates, "coverage")
                check([a["update"] for a in z["progress"]] == list(range(1, updates+1)), "progress")
                check(not z["warnings"]["capacity_or_invalid"], "physics failure")
                observations[key] = z
                files[key] = name
            wall.append(data["steady"]*len(keys)/n)
            samples += data["world_decisions"]
            runs[name] = dict(sha256=sha(f), phases=data["phases"], init_s=data["init_s"],
                              peak=data["peak_torch"], transfer=data["transfer"], steady=data["steady"])
        costs.append(dict(wall_s=duration, per_update_s=max(wall)))
        print(mode, len(observations), "of 6", round(duration, 2), flush=True)
    received = time.perf_counter()
    check(samples == 6*1024*32*updates and set(map(int, observations)) == set(seeds), "equal decisions")
    for s, item in observations.items():
        for u, snap in item["saved"].items():
            check(sha(path/files[s]/s/f"u{u}.pt") == snap["sha256"], "snapshot mismatch")
    return dict(mode=mode, initialized_at=clock, waves=costs, workers=runs, seconds_gpu=received-start,
                observations=observations, locations=files, decisions=samples,
                steady=sum(w["per_update_s"] for w in costs), start_clock=start)


def choose(arm, table):
    options = {"independent": INDEPENDENT, "shared": SHARED, "dynamic": ("swap4",)}[arm]
    valid = [m for m in options if len(table[m]) == 2 and all(q["first"] is None for q in table[m])]
    if not valid:
        return None
    return min(valid, key=lambda m: (sum(x["steady"] for x in table[m]), m))


def release_full(arm, table):
    reference, mode = choose("independent", table), choose(arm, table)
    if not reference or not mode:
        return False, mode, []
    ratios = [a["steady"]/b["steady"] for a, b in zip(table[mode], table[reference], strict=True)]
    return arm == "independent" or max(ratios) < .97, mode, ratios


def select(root, job):
    table = {mode: [] for mode in MODES}
    for b in (1, 2):
        ref = None
        for mode in MODES:
            key = f"probe-{b}-{mode}"
            if read(root/f"state/{key}.json")["state"] != "done":
                continue
            r = read(root/f"receipts/{key}.json")
            check(r["id"] == key and r["plan"] == sha(root/"plan.json") and r["mode"] == mode
                  and r["eligible"], "pilot binding")
            if mode == "solo1":
                ref = r["observations"]
            if ref is None:
                continue
            table[mode].append(dict(block=b, steady=r["steady"], wall=r["seconds_gpu"],
                                    **identity(ref, r["observations"])))
    ok, mode, ratios = release_full(job["arm"], table)
    return dict(eligible=ok, selected=mode, trials=table, relative_to_independent=ratios)


def external(folder, seed, ms=MS):
    """CPU process with no visible GPU. All cases, even failures, are scored in chronological order."""
    check(os.environ.get("CUDA_VISIBLE_DEVICES") == "-1", "CPU-only judge")
    from tools.rf_dex26 import evaluate
    from robofidelity import dex26 as h
    h.t.set_num_threads(1)
    data = read(folder.parent/"done.json")["records"][str(seed)]
    agent = h.Agent(h.t.device("cpu"), seed)
    check(h.digest(agent.actor.state_dict()) == data["initial"], "identity")
    results = {}
    for u in POINTS:
        file = folder/f"u{u}.pt"
        rec = data["saved"][str(u)]
        check(sha(file) == rec["sha256"], "weights")
        cp = h.t.load(file, map_location="cpu", weights_only=True)
        check((cp["seed"], cp["updates"], cp["ms"], cp["task"], cp["arm"]) ==
              (seed, u, ms, "spin", "motion") and h.digest(cp["actor"]) == rec["actor"], "checkpoint")
        agent.actor.load_state_dict(cp["actor"])
        a = [evaluate("spin", agent.actor.eval(), k, 32, dt=1.)[0] for k in PANELS]
        for z in a:
            validate_panel(z)
        verdict = qualified(a)
        # Time is excluded from identity comparison but counted in the wall at the actual return.
        detail = [{k: v for k, v in z.items() if k != "seconds"} for z in a]
        out = folder/f"evaluation-{u}.json"
        write(out, detail)
        results[str(u)] = dict(qualified=verdict, sha256=sha(out), signature=signature(detail),
                               success=sum(z["success"] for z in a), drops=sum(z["drop"] for z in a),
                               limit=sum(z["limit"] for z in a), clock=time.perf_counter())
        print(seed, u, results[str(u)]["success"], verdict, flush=True)
    write(folder/"exam.json", results)


def passing(records):
    """One identity can contribute only its earliest adjacent pair at the ordered test points."""
    prior = False
    for u in POINTS:
        z = records[str(u)]
        if z["qualified"] and prior:
            return z["clock"]
        prior = z["qualified"]
    return None


def full(root, folder, job, *, worker=None, layouts=layout, modes=MODES):
    src = read(root/f"receipts/select-{job['arm']}.json")
    mode = src["selected"]
    check(src["plan"] == sha(root/"plan.json") and mode in modes, "selected geometry")
    study = training(folder, job, mode, worker=worker, layouts=layouts)
    start = study["start_clock"]
    def one(s):
        loc = folder/study["locations"][str(s)]/str(s)
        cpu = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="1")
        with (loc/"native.txt").open("xb") as f:
            subprocess.run([sys.executable, "-B", "-u", str(worker or Path(__file__)), "judge", str(loc), str(s)],
                           env=cpu, stdout=f, stderr=subprocess.STDOUT, check=True)
        results = read(loc/"exam.json")
        for u in POINTS:
            path = loc/f"evaluation-{u}.json"
            z = results[str(u)]
            check(sha(path) == z["sha256"] and signature(read(path)) == z["signature"] and
                  qualified(read(path)) == z["qualified"], "native judgment")
            z["clock"] -= start
        return s, results
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        records = dict(pool.map(one, job["seeds"]))
    elapsed = time.perf_counter()-start
    times = {k: passing(v) for k, v in records.items()}
    delivered = sorted(v for v in times.values() if v is not None)
    check(all(study["seconds_gpu"] < x <= elapsed for x in delivered), "monotonic delivery")
    return dict(**study, eligible=True, evaluation=records, confirmations=times, confirmed=len(delivered),
                kept=sum(t is not None and records[s]["512"]["qualified"] for s, t in times.items()),
                complete_s=elapsed, t4=delivered[K-1] if len(delivered) >= K else None,
                policies_per_h=3600*len(delivered)/elapsed,
                scope="One card. Fresh policies, training plus six parallel native judges. Pilot cost separate.")


def compare(a, b):
    check(a["job"]["seeds"] == b["job"]["seeds"] and a["decisions"] == b["decisions"], "cohort")
    training_diff = identity(a["observations"], b["observations"])
    changed = [(s, u) for s in a["evaluation"] for u in POINTS
               if a["evaluation"][s][str(u)]["signature"] != b["evaluation"][s][str(u)]["signature"]]
    valid = not (training_diff["first"] or changed)
    enough = valid and a["t4"] is not None and b["t4"] is not None
    return dict(eligible=valid, training=training_diff, evaluation_changes=changed,
                delivered=[a["confirmed"], b["confirmed"]], retained=[a["kept"], b["kept"]],
                complete_s=[a["complete_s"], b["complete_s"]], t4=[a["t4"], b["t4"]],
                ratio=a["t4"]/b["t4"] if enough else None,
                saving=1-b["t4"]/a["t4"] if enough else None,
                throughput_ratio=b["policies_per_h"]/a["policies_per_h"] if valid and a["confirmed"] else None)


def measure(root, folder, job):
    k = job["kind"]
    if k == "parent":
        return inspect_parent(root)
    if k == "probe":
        return dict(eligible=True, **training(folder, job, job["mode"]))
    if k == "select":
        return select(root, job)
    if k == "full":
        return full(root, folder, job)
    check(k == "comparison", "task kind")
    return compare(*(read(root/f"receipts/{name}.json") for name in job["needs"]))


if __name__ == "__main__":
    check(__debug__ and os.getenv("CODEX_HOOK") == "0", "D54 execution")
    op, path, *args = sys.argv[1:]
    if op == "worker":
        from robofidelity.handshare26 import run
        count, mode, *seeds = args
        run(Path(path), list(map(int, seeds)), MS, int(count), mode == "swap4")
    else:
        check(op == "judge" and len(args) == 1, "manual commands unsupported")
        external(Path(path), int(args[0]))
