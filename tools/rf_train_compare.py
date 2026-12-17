"""Offline paired analysis for tools/rf_train.py. No training or simulation.

CUDA_VISIBLE_DEVICES=-1 python -B tools/rf_train_compare.py local/trials --output local/report.json

The report uses content hashes rather than directory names. A failed or
unfinished run contributes no samples. Numerical mismatches are observations.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from robofidelity.rf_train import ARMS, SOLVERS, sha

METRICS = ("mean_reward", "speed_mae", "actor_loss", "critic_loss", "grad_norm",
           "auxiliary_loss", "bonus", "actor_delta", "curvature_rad2")
COUNTS = ("partial", "complete", "falls", "joint_limit_events", "warn_linesearch",
          "warn_solver", "warn_other", "exchange_events", "locked_windows", "supported")
RUNTIME = ("device", "torch", "cuda", "mujoco", "mjwarp", "warp", "python", "xml")
INITIAL = ("initial_sha256", "schedule_sha256", "initial_state_sha256")
SHAPES = dict(q=(32,512,19), v=(32,512,18), raw=(32,512,12), force=(32,10,512,4),
              labels=(32,512,6), swap=(32,512), reward=(32,512), done=(32,512),
              bootstrap=(32,512), adv=(32,512), returns=(32,512), ids=(32,2048))
VECTORS = ("initial", "first_unclipped", "update", "exp_avg", "exp_avg_sq")


class Invalid(ValueError):
    """Only literal diagnostic codes are allowed into the public export."""


def check(ok, code):
    if not ok:
        raise Invalid(code)


def digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, allow_nan=False).encode()).hexdigest()


def sha_string(x):
    check(isinstance(x, str) and re.fullmatch("[0-9a-f]{64}", x), "bad_digest")
    return x


def clocks(update):
    return dict(policy_decisions=update * 16384, feedback_steps=update * 163840,
                physics_steps=update * 1638400, optimizer_steps=update * 32)


def stats(left, right):
    import numpy as np
    check(left.shape == right.shape and left.dtype == right.dtype, "shape_or_dtype_mismatch")
    a, b = left.ravel().astype("f8"), right.ravel().astype("f8")
    check(np.isfinite(a).all() and np.isfinite(b).all(), "nonfinite_comparison")
    neq = a != b
    changed = int(neq.sum())
    first = [int(i) for i in np.unravel_index(neq.argmax(), left.shape)] if changed else None
    d = b-a
    aa, bb, dd = (float(np.sqrt((x*x).sum())) for x in (a, b, d))
    cos = float((a*b).sum() / (aa*bb)) if aa and bb else None
    return dict(n=a.size, changed=changed, first=first, max_abs=float(np.abs(d).max()),
                left_norm=aa, right_norm=bb, delta_norm=dd, relative=dd/aa if aa else None,
                cosine=None if cos is None else max(-1., min(1., cos)),
                bytes_equal=left.tobytes() == right.tobytes())


def binary_stats(left, right):
    import numpy as np
    check(np.isin(left, [0,1]).all() and np.isin(right, [0,1]).all(), "invalid_binary_signal")
    return dict(n=left.size, left=int(left.sum()), right=int(right.sum()),
                lost=int(((left == 1) & (right == 0)).sum()),
                gained=int(((left == 0) & (right == 1)).sum()))


def load_probe(path, expected):
    import numpy as np
    with np.load(path / "first_update.npz", allow_pickle=False) as data:
        x = {k:data[k] for k in (*SHAPES, *VECTORS)}
    check(all(x[k].shape == shape for k, shape in SHAPES.items()), "probe_shape")
    check(all(x[k].shape == x["initial"].shape and x[k].ndim == 1 for k in VECTORS), "vector_shape")
    check(all(np.isfinite(a).all() for a in x.values()), "probe_nonfinite")
    check(hashlib.sha256(x["initial"].tobytes()).hexdigest() == expected, "probe_initial")
    check(np.all(np.sort(x["ids"].reshape(4, -1), axis=1) == np.arange(16384)), "permutation")
    return x


def probe_metrics(a, b):
    arrays = {k:stats(a[k], b[k]) for k in (*SHAPES, *VECTORS)}
    events = {k:binary_stats(a[k], b[k]) for k in ("swap", "done")}
    events["sustained"] = binary_stats(a["labels"][:,:,4:], b["labels"][:,:,4:])
    events["positive_advantage"] = binary_stats(a["adv"] > 0, b["adv"] > 0)
    events["load_threshold"] = binary_stats(a["force"] >= 14.917486248, b["force"] >= 14.917486248)
    events["unloaded"] = binary_stats(a["force"] < 1., b["force"] < 1.)
    return dict(arrays=arrays, events=events)


def checkpoint(path, update, result, start, record):
    import torch
    import numpy as np
    file = path / f"update-{update:06d}.pt"
    check(record["name"] == file.name and sha(file) == record["sha256"], "checkpoint_digest")
    data = torch.load(file, map_location="cpu", weights_only=True)
    check(data["seed"] == result["seed"] and data["update"] == update and
          data["protocol"] == result["protocol"] and data["arm"] == "keep_avg" and
          data["treatment"] == result["arm"] and data["source_files"] == start["source_files"]
          and all(data[k] == start[k] for k in INITIAL[:2]), "checkpoint_identity")
    states = data["optimizer"]["state"]
    check(len(states) == 17 and all(int(x["step"]) == update*32 for x in states.values()), "adam_clock")
    h = hashlib.sha256()
    for key, tensor in sorted(data["actor"].items()):
        h.update(key.encode())
        h.update(tensor.contiguous().numpy().tobytes())
    weights = np.concatenate([x.numpy().ravel() for x in data["actor"].values()])
    check(np.isfinite(weights).all(), "nonfinite_actor")
    return weights, h.hexdigest()


def read_run(path):
    result = json.loads((path / "result.json").read_bytes())
    start = json.loads((path / "start.json").read_bytes())
    protocol = result["protocol"]
    solver, arm, seed, steps = protocol["solver"], result["actual_arm"], result["seed"], result["update"]
    check(solver in SOLVERS and arm in ARMS and protocol["P08_treatment"] == arm and
          result["arm"] == ("band" if arm == "band" else "coupled") and
          type(seed) is int and type(steps) is int and 1 <= steps <= 512, "trial_identity")
    check(result["status"] == "trained" and result["training_complete"] and
          protocol["updates"] == steps and protocol["worlds"] == 512 and
          protocol["project"] == "RoboFidelity" and start["optimizer_start"] == 0, "incomplete_training")
    check(all(result[k] == start[k] for k in ("id", "seed", "protocol", "arm", "actual_arm",
                                              "source_files", *RUNTIME, *INITIAL[:2])), "start_identity")
    check(all(bool(result["construction_calls"][k]) == flag
              for k,flag in zip(("order","cone","grad"), SOLVERS[solver])), "dispatch")
    log = path / "progress.jsonl"
    check(sha(log) == result["progress_sha256"], "progress_digest")
    rows = [json.loads(line) for line in log.read_bytes().splitlines()]
    check(len(rows) == steps, "missing_updates")
    series, actors, hashes = [], {}, {}
    totals = dict.fromkeys(COUNTS, 0)
    for i, row in enumerate(rows, 1):
        check(row["update"] == i and row["id"] == result["id"] and
              all(row[k] == v for k,v in clocks(i).items()), "progress_clock")
        check(all(math.isfinite(row[k]) for k in METRICS), "nonfinite_metrics")
        for k in COUNTS:
            count = row["counts"][k]
            check(type(count) is int and count >= 0, "invalid_count")
            totals[k] += count
            check(totals[k] == row["totals"][k], "running_totals")
        series.append({**{k:row[k] for k in METRICS}, **{k:row["counts"][k] for k in COUNTS}})
        if i in (1,steps) or i % 64 == 0:
            values, hashes[i] = checkpoint(path, i, result, start, row["checkpoint"])
            if i in (1,steps):
                actors[i] = values
    check(hashes[steps] == result["actor_hash"] and all(
        rows[-1][k] == result[k] for k in (*clocks(steps), "checkpoint", "totals", *METRICS)), "final_record")
    check(math.isfinite(result["train_wall_s"]) and result["train_wall_s"] > 0, "bad_wall_clock")
    initial = {k:sha_string(start[k]) for k in INITIAL}
    if protocol["first_update_probe"]:
        check(sha(path / "first_update.npz") == result["probe_sha256"], "probe_digest")
        arrays = load_probe(path, initial["initial_sha256"])
        check(int(arrays["swap"].sum()) == series[0]["exchange_events"], "probe_exchange_count")
    else:
        check(result["probe_sha256"] is None, "probe_unexpected")
    sources = start["source_files"]
    meta = dict(result_sha256=sha(path / "result.json"), start_sha256=sha(path / "start.json"),
                solver=solver, arm=arm, seed=seed, updates=steps, clocks=clocks(steps),
                train_wall_s=result["train_wall_s"], progress_sha256=sha(log),
                probe_sha256=result["probe_sha256"], initial=initial, totals=totals,
                first=series[0], last=series[-1], actor_snapshots=hashes, actor_final=hashes[steps],
                final_checkpoint=result["checkpoint"]["sha256"], stack_sha256=digest([start[k] for k in RUNTIME]),
                source_sha256=digest(sources), adapter=sha_string(sources["adapter"]),
                learner=sha_string(sources["learner_sha256"]))
    return dict(path=path, meta=meta, series=series, actors=actors)


def compare(left, right):
    x, y = left["meta"], right["meta"]
    check((x["seed"], x["arm"], x["updates"]) == (y["seed"], y["arm"], y["updates"]), "group_mismatch")
    diff = [k for k in ("stack_sha256","source_sha256","clocks") if x[k] != y[k]]
    diff += [k for k in INITIAL if x["initial"][k] != y["initial"][k]]
    if bool(x["probe_sha256"]) != bool(y["probe_sha256"]):
        diff.append("probe")
    pair = dict(left=x["result_sha256"], right=y["result_sha256"], seed=x["seed"], arm=x["arm"],
                updates=x["updates"], solvers=[x["solver"], y["solver"]], mismatched=diff)
    if diff:
        return pair
    history = list(zip(left["series"], right["series"], strict=True))
    changed = {}
    for k in (*METRICS, *COUNTS):
        indices = [i for i,(a,b) in enumerate(history, 1) if a[k] != b[k]]
        if indices:
            changed[k] = dict(first=indices[0], changes=len(indices),
                              max_abs=max(abs(a[k]-b[k]) for a,b in history))
    pair["history"] = changed
    pair["different_updates"] = sum(a != b for a,b in history)
    pair["actors"] = {str(i):stats(a,right["actors"][i]) for i,a in left["actors"].items()}
    pair["different_actor_snapshots"] = [i for i,h in x["actor_snapshots"].items()
                                         if h != y["actor_snapshots"][i]]
    if x["probe_sha256"]:
        a, b = (load_probe(run["path"], run["meta"]["initial"]["initial_sha256"])
                for run in (left, right))
        pair["probe"] = probe_metrics(a,b)
    return pair


def report(root):
    markers = ("result.json", "failure.txt", "start.json", "progress.jsonl")
    paths = {p.parent for name in markers for p in root.rglob(name)}
    check(paths, "no_trials")
    groups, failures = defaultdict(list), []
    seen = set()
    for path in sorted(paths):
        key = next(name for name in markers if (path / name).is_file())
        fingerprint = sha(path / key)
        if (path / "failure.txt").is_file() or key != "result.json":
            failures.append(dict(evidence=fingerprint, reason="failed" if
                                 (path / "failure.txt").is_file() else "unfinished"))
            continue
        try:
            run = read_run(path)
            check(fingerprint not in seen, "duplicate_result")
            seen.add(fingerprint)
            meta = run["meta"]
            groups[meta["seed"],meta["arm"],meta["updates"]].append(run)
        except Exception as exc:
            failures.append(dict(evidence=fingerprint, reason=str(exc) if isinstance(exc, Invalid)
                                 else type(exc).__name__))
    trials, pairs = [], []
    for group in sorted(groups):
        runs = sorted(groups[group], key=lambda r: (list(SOLVERS).index(r["meta"]["solver"]),
                                                   r["meta"]["result_sha256"]))
        trials.extend(r["meta"] for r in runs)
        pairs.extend(compare(a,b) for a,b in itertools.combinations(runs, 2))
    return dict(schema="rf-train-1", trials=trials, pairs=pairs, failures=failures,
                interpretation=[
                    "Run IDs are result SHA-256. Each pair uses the left run as the reference.",
                    "Probe indices are zero based. Force axes are action, 2 ms endpoint, world, foot.",
                    "Other trajectory axes begin with action and world. PPO update numbers begin at 1.",
                    "First unclipped gradient spans one minibatch. Update spans all 32 Adam steps.",
                    "Events count changed positions. They are not independent training samples.",
                    "Wall times include setup, checkpoint writes and optional probes. No external scores."
                ])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    import torch
    torch.set_num_threads(1)
    result = report(args.root)
    output = json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf8") as f:
        f.write(output + "\n")
    mismatches = sum(bool(r["mismatched"]) for r in result["pairs"])
    print("trials",len(result["trials"]),"pairs",len(result["pairs"]),
          "mismatched",mismatches,"failures",len(result["failures"]),"sha256",sha(args.output))
    if result["failures"] or mismatches:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
