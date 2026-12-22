"""Score checkpoints of tools/rf_wide.py with the frozen E12 judge (0.2 ms, MJWarp 4.0.0, all three panels).

The judge, its panels and its strict rule are untouched. Only the checkpoint loader is replaced, as in
tools/rf_behavior_eval.py. Run it in the 4.0.0 environment, never in the training environment.

    CODEX_HOOK=0 WARP_CACHE_PATH=... python -B -u tools/rf_wide_eval.py RUN_DIR OUT.json --pairs 970001:384 970002:384 ...
Eight policies per call reproduce the historical batch of 9,216 worlds; other counts are allowed for screening.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"tools"), str(ROOT/"scripts")]
PIN = "c56ee505978077f8cfda4e965727b494622fe0b74f513ef79c29b6fb07e45537"


def policies(run, pairs):
    import torch as t
    from tools.rf_world_state import check, digest, load
    out = []
    for seed, update in pairs:
        folder = run/str(seed)
        file = folder/f"update-{update:06d}.pt"
        cp = t.load(file, map_location="cpu", weights_only=True)
        start = load(folder/"start.json")
        proto = cp["protocol"]
        check(cp["seed"] == seed and cp["update"] == update and cp["arm"] == "keep_avg" and cp["treatment"] == "coupled"
              and proto["project"] == "RoboFidelity-wide-v1" and proto["method"] == start["arm"]
              and proto["feedback_ms"] == 2 and proto["decision_ms"] == 20 and proto["training_worlds"] == 512
              and cp["initial_sha256"] == start["initial_sha256"], "checkpoint identity")
        states = cp["optimizer"]["state"]
        check(len(states) == 17 and all(int(x["step"]) == 32*update for x in states.values()), "adam clock")
        h = hashlib.sha256()
        for k, v in sorted(cp["actor"].items()):
            check(bool(t.isfinite(v).all()), "nonfinite")
            h.update(k.encode())
            h.update(v.contiguous().numpy().tobytes())
        out.append((dict(seed=seed, method=proto["method"], update=update, actor=h.hexdigest(), checkpoint=digest(file)), cp["actor"]))
    return out


def reduce(report):
    """Strict verdict per policy from the judge's own rows."""
    from tools import rf_six_report as scoring
    from tools.rf_world_state import check
    out = {}
    for row in report["rows"]:
        scoring.qualify_row(row)
        z = out.setdefault((row["seed"], row["update"]), dict(seed=row["seed"], update=row["update"], method=row["method"],
                           checkpoint=row["checkpoint"], actor=row["actor"], panels={}, fall=0, joint_limit=0, nonfinite=0, warnings=0))
        check(row["panel"] not in z["panels"], "repeated panel")
        z["panels"][row["panel"]] = row["strict"]
        for k in ("fall", "joint_limit", "nonfinite", "warnings"):
            z[k] += row["all384"][k]
    for z in out.values():
        check(len(z["panels"]) == 3, "missing panel")
        z["strict"] = sum(z["panels"].values())
        z["qualified"] = bool(scoring.passing(list(z["panels"].values()), z["fall"]) and not z["joint_limit"] and not z["nonfinite"])
    return list(out.values())


def main(a):
    from tools import rf_six_evaluate as judge
    from tools.rf_world_state import check, digest, load, save
    check(digest(judge.__file__) == PIN, "the judge changed")
    check(not a.out.exists() and len(set(a.pairs)) == len(a.pairs), "new output, distinct policies")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    raw = a.out.with_name(a.out.stem+"-rows.json")
    if not raw.exists():
        with patch.object(judge, "inputs", lambda *unused: policies(a.run, a.pairs)):
            judge.evaluate(a.run, "wide", 0, raw, Path(a.tmp), (0,) if a.cross_check else ())
    report = load(raw)
    check(report["worlds"] == 1152*len(a.pairs) and report["physics_steps"] == report["worlds"]*60000, "coverage")
    rows = reduce(report)
    check({(r["seed"], r["update"]) for r in rows} == set(a.pairs), "policies")
    save(a.out, dict(schema="rf.wide.score.v1", rows=rows, raw=digest(raw), judge=PIN, loader=digest(__file__), physics_ms=.2,
                     mjwarp=report["mjwarp"], loop_s=report["loop_s"], elapsed_s=report["elapsed_s"], policies=len(rows)))
    for r in rows:
        print(r["method"], r["seed"], r["update"], r["strict"], r["fall"], "qualified" if r["qualified"] else "-", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--pairs", nargs="+", required=True, type=lambda s: tuple(int(x) for x in s.split(":")))
    p.add_argument("--tmp", default="/dev/shm")
    p.add_argument("--cross-check", action="store_true", help="also run the historical locked scorer on the first policy")
    a = p.parse_args()
    if os.getenv("CODEX_HOOK") != "0" or os.getenv("W61_SLOTS") or not __debug__:
        raise SystemExit("independent process required")
    main(a)
