"""Two-ms LEAP rotation. Compare shared execution to a matched four-slot capacity and fastest full card."""
from __future__ import annotations

import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"scripts"), str(ROOT/"tools")]
from tools import rf_handshare26 as prior
from tools.rf_pool import check, sha, read

DEVICE = "bb5a03a9b312cb7b38a1d2eef716d4bf13ca5ced6149a6c2b5684afb754a651c"
OLD = "e5158921af9ac99d19de7ecb422dd802c3545321c72513616293834af4cb84be"
MS = 2
PILOTS = (2703101, 2703121)
ARMS = ("independent", "shared", "capped", "dynamic")
BASE = (*prior.INDEPENDENT, "pool2", "pool3", "pool4", "pool6", "swap4")
MODES = (*BASE, *(m+"g" for m in BASE))
GROUPS = dict(independent=tuple(m for m in MODES if m.startswith("solo")),
              shared=tuple(m for m in MODES if m.startswith("pool")),
              capped=tuple(m for m in MODES if m.startswith(("pool2", "pool3", "pool4"))),
              dynamic=("swap4", "swap4g"))


def layout(mode, seeds):
    check(len(seeds) == len(set(seeds)) == 6 and mode in MODES, "worker plan")
    name = mode.removesuffix("g")
    if name == "pool4":
        return [[list(seeds[:4])], [list(seeds[4:])]]
    return prior.layout(name, seeds)


def design():
    jobs = {"basis": dict(kind="basis", cpu=True)}
    pilots = []
    for b, first in enumerate(PILOTS, 1):
        for m in (MODES if b == 1 else MODES[::-1]):
            k = f"pilot-{b}-{m}"
            jobs[k] = dict(kind="pilot", block=b, mode=m, seeds=list(range(first, first+6)),
                           ms=MS, updates=16, needs=["basis"])
            pilots.append(k)
    for label in ARMS:
        jobs["select-"+label] = dict(kind="select", cpu=True, arm=label, after=pilots, needs=["basis"])
    previous = ["select-"+label for label in ARMS]
    for b, first in enumerate(prior.FULL, 1):
        for label in (ARMS if b == 1 else ARMS[::-1]):
            key = f"train-{b}-{label}"
            jobs[key] = dict(kind="train", ms=MS, arm=label, block=b, updates=512,
                             seeds=list(range(first, first+6)), points=list(prior.POINTS), panels=list(prior.PANELS),
                             needs=["select-"+label], after=previous)
            previous = [key]
        for left, right in (("independent", "shared"), ("independent", "dynamic"),
                            ("capped", "dynamic"), ("shared", "dynamic")):
            jobs[f"compare-{b}-{left}-{right}"] = dict(kind="compare", block=b, cpu=True,
                needs=[f"train-{b}-{left}", f"train-{b}-{right}"])
        jobs[f"step-{b}"] = dict(kind="step", block=b, cpu=True, needs=[f"train-{b}-shared"])
    return jobs


def jobs(root):
    for sub, h in (("handshare26", OLD), ("handgpu26", prior.PARENT), ("resume27", DEVICE)):
        check(sha(root.parent/sub/"plan.json") == h, "upstream identity")
    return design()


def parent(root):
    for sub, h in (("handshare26", OLD), ("handgpu26", prior.PARENT)):
        top = root.parent/sub
        end = read(top/"lanes-complete.json")
        check(end["plan"] == h == sha(top/"plan.json") and set(end["states"].values()) == {"done"},
              "missing source")
    for name in ("robofidelity/dex26.py", "tools/rf_dex26.py", "robofidelity/hand_gpu26.py",
                 "robofidelity/platform26.py"):
        check(sha(root.parent/"handgpu26"/"repo"/name) == sha(ROOT/name), "hand protocol changed")
    ref = root.parent/"handgpu26/receipts"
    check(read(ref/"physics-2.json")["eligible"], "two-ms validation")
    values = {}
    for b in (1, 2):
        key = f"native-u{b}-spin-motion-2"
        q = read(ref/(key+".json"))
        check(q["plan"] == prior.PARENT and q["id"] == key and q["eligible"], "reference identity")
        values[key] = {}
        for u in prior.POINTS:
            a = q["scores"][str(u)]
            for panel in a:
                prior.validate_panel(panel)
            values[key][str(u)] = prior.qualified(a)
    return dict(eligible=all(x["448"] and x["512"] for x in values.values()), basis=values)


def fastest(trials, label):
    valid = [m for m in GROUPS[label] if len(trials[m]) == 2 and
             [z["block"] for z in trials[m]] == [1, 2] and all(z["first"] is None for z in trials[m])]
    return min(valid, key=lambda m: (sum(x["steady"] for x in trials[m]), m)) if valid else None


def choose(trials):
    selected = {arm: fastest(trials, arm) for arm in ARMS}
    def win(a, b):
        left, right = selected[a], selected[b]
        return bool(left and right and all(x["steady"] < .97*y["steady"] for x, y in
                                            zip(trials[left], trials[right], strict=True)))
    # Fixed 4+2 is an explicit opponent. Do not launch a second identical fixed layout.
    dynamic = win("dynamic", "capped") and win("dynamic", "independent")
    shared = win("shared", "independent")
    return selected, dict(independent=selected["independent"] is not None, shared=shared,
                          dynamic=dynamic, capped=dynamic and
                          (not shared or selected["shared"] != selected["capped"]))


def select(root, job):
    trials = {m: [] for m in MODES}
    for b in (1, 2):
        first = None
        for m in MODES:
            k = f"pilot-{b}-{m}"
            if read(root/f"state/{k}.json")["state"] != "done":
                continue
            row = read(root/f"receipts/{k}.json")
            check(row["plan"] == sha(root/"plan.json") and row["mode"] == m and row["id"] == k
                  and row["job"]["ms"] == MS and row["eligible"], "pilot identity")
            if m == "solo1":
                first = row["observations"]
            if first is None:
                continue
            trials[m].append(dict(steady=row["steady"], wall_s=row["seconds_gpu"], block=b,
                                  **prior.identity(first, row["observations"])))
    best, run = choose(trials)
    return dict(eligible=run[job["arm"]], selected=best[job["arm"]], choices=best, run=run, trials=trials)


def step(root, job):
    """Different step sizes are different algorithms. Compare independent quality, never identity."""
    b = job["block"]
    key = f"train-{b}-shared"
    a = read(root.parent/f"handshare26/receipts/{key}.json")
    x = read(root/f"receipts/{key}.json")
    check(a["plan"] == OLD and a["job"]["ms"] == 5 and x["job"]["ms"] == 2
          and a["job"]["seeds"] == x["job"]["seeds"] and a["decisions"] == x["decisions"], "dose")
    rows = {}
    for s, original in a["observations"].items():
        check(x["observations"][s]["initial"] == original["initial"], "matched inputs")
        rows[s] = [{u: [p["success"], p["drops"], p["limit"], p["qualified"]]
                    for u, p in y["evaluation"][s].items()} for y in (a, x)]
    return dict(eligible=True, ms=[5, 2], confirmed=[a["confirmed"], x["confirmed"]], pairs=rows)


def measure(root, folder, job):
    k = job["kind"]
    if k == "basis":
        return parent(root)
    if k == "pilot":
        return dict(eligible=True, **prior.training(folder, job, job["mode"], worker=__file__, layouts=layout))
    if k == "select":
        return select(root, job)
    if k == "train":
        return prior.full(root, folder, job, worker=__file__, layouts=layout, modes=MODES)
    if k == "step":
        return step(root, job)
    check(k == "compare", "job type")
    return prior.compare(*(read(root/f"receipts/{key}.json") for key in job["needs"]))


if __name__ == "__main__":
    check(__debug__ and os.getenv("CODEX_HOOK") == "0", "D54 execution")
    op, path, *args = sys.argv[1:]
    if op == "worker":
        from robofidelity import handgraph27, handshare26
        count, mode, *seeds = args
        check(mode in MODES, "worker")
        handshare26.run(Path(path), list(map(int, seeds)), MS, int(count), mode.startswith("swap"),
                        factory=handgraph27.Agent if mode.endswith("g") else handshare26.h.Agent)
    else:
        check(op == "judge" and len(args) == 1, "judge")
        prior.external(Path(path), int(args[0]), ms=MS)
