"""Recheck the two four-worker CPU studies from published arrays, private quotas and terminal receipts."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from robofidelity import forecast27 as forecast, transfer27 as scoring
from tools import rf_horizon27 as horizon, rf_transfer27 as transfer
from tools.rf_review27 import Batch
from tools.rf_pool import check, sha


def numerics(a, b, path="", tol=1e-12):
    """Never tolerate different identities, decisions, integral values or missing outputs."""
    if isinstance(a, dict):
        check(isinstance(b, dict) and a.keys() == b.keys(), "fields "+path)
        return sum(numerics(v, b[k], path+"/"+str(k), tol) for k, v in a.items())
    if isinstance(a, list):
        check(isinstance(b, list) and len(a) == len(b), "length "+path)
        return sum(numerics(x, y, path+"/"+str(i), tol) for i, (x, y) in enumerate(zip(a, b, strict=True)))
    check(type(a) is type(b), "type "+path)
    if type(a) is float:
        check(math.isfinite(a) and math.isfinite(b) and abs(a-b) <= tol, "numeric mismatch "+path)
    else:
        check(a == b, "value "+path)
    return int(a != b)


def binary(batch, key, file, expected):
    ref = f"runs/{key}/{file}"
    f = batch.top/ref
    check(batch.files[ref] == dict(bytes=f.stat().st_size, sha256=expected) and sha(f) == expected,
          "binary mismatch "+ref)
    return f


def archive(batch, key, file, digest):
    import numpy as np
    with np.load(binary(batch, key, file, digest), allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


def verify_quota(arm, seed, raw):
    """Every single 32-action window must be within budget, even when totals happen to agree."""
    import numpy as np
    n = transfer.UPDATES
    check(len(raw)*8 == transfer.WORLD_WORK, "private roster size")
    z = np.unpackbits(np.frombuffer(raw, dtype=np.uint8), bitorder="little").reshape(
        n, scoring.ROLL, scoring.WORLD)
    check((z.sum((1, 2)) == scoring.ROLL*scoring.QUOTA).all(), "per-update budget")
    if arm in ("periodic", "stagger"):
        check((z == scoring.choose(arm, "", seed, 0, None, None)).all(), "clock identity")
    else:
        check(arm in scoring.ARMS and (z == z[:, :1]).all(), "roster duration")
        if arm == "random":
            for u in range(n):
                check((z[u] == scoring.choose(arm, "", seed, u, None, None)).all(), "random stream")
    return int(z.sum())


def train_record(batch, row, model_hashes):
    j, key = row["job"], row["id"]
    p = f"runs/{key}/progress.jsonl"
    records = batch.item(p, lines=True)
    check(batch.files[p]["sha256"] == row["progress"] and len(records) == transfer.UPDATES and
          all(v["update"] == u and math.isfinite(v["loss"]) and math.isfinite(v["reward"])
              for u, v in enumerate(records, 1)), "complete training log")
    masks = binary(batch, key, "masks.bin", row["masks"]).read_bytes()
    fine = verify_quota(j["arm"], j["seed"], masks)
    w = row["work"]
    check(w["actions"] == transfer.WORLD_WORK and fine == w["fine"] == 65536 and w["steps"] ==
          (w["actions"]+fine)*10 and row["clocks"] > row["exam_s"] > 0, "simulation accounting")
    check(set(row["points"]) == set(map(str, transfer.POINTS)) and
          row["history"]["512"] == [e["result"] for e in row["terminal"][:2]], "snapshot")
    for u, item in row["points"].items():
        check(batch.files[f"runs/{key}/u{u}.pt"]["sha256"] == item["sha256"], "published checkpoint")
    expected = {str(u): model_hashes[j["robot"], u, j["group"]] for u in scoring.AGES
                if j["arm"] in scoring.LEARNED}
    check(row["models"] == expected and j["seed"] in transfer.SPLIT[j["group"]], "held-out model")
    return Counter(actions=w["actions"], fine=fine, microsteps=w["steps"], iterations=len(records), runs=1)


def label_check(data, rows):
    """Use conditional means over enumerated subsets to recover the cross-world target."""
    import numpy as np
    m = scoring.subsets()
    check(len(m) == 1820 and len(rows) == transfer.WINDOWS, "label size")
    sensitivity = []
    negatives = 0
    for i, r in enumerate(rows):
        c, v, q = (data[k][i] for k in ("constant", "linear", "quad"))
        costs = scoring.evaluate(m, c, v, q)
        y = data["y"][i]
        delta = np.array([costs[col == 0].mean()-costs[col == 1].mean() for col in m.T])
        check(np.isfinite(y).all() and np.allclose(delta/max(costs.mean()/16, 1e-12), y[:, 1],
              rtol=1e-10, atol=1e-10), "balanced 4/16 target")
        check(np.allclose([costs.min(), costs.mean(), costs.max()], [r[k] for k in ("min", "mean", "max")],
              rtol=1e-12, atol=1e-12) and int((y[:, 0] < 0).sum()) == r["negative_personal"], "label values")
        negatives += r["negative_personal"]
        chk = r["reference_check"]
        check((chk is not None) == (i in (0, 3, 7)), "sensitivity sample")
        if chk is not None:
            sensitivity.append(chk)
    return negatives, sensitivity


def refit(batch, row, labels):
    import numpy as np
    j = row["job"]
    check(j["fit"] == row["parents"] == list(transfer.SPLIT[3-j["target_group"]]) and
          j["test"] == list(transfer.SPLIT[j["target_group"]]) and
          not set(j["test"]).intersection(row["parents"]), "fit subjects")
    def get(seed):
        return labels[j["robot"], j["age"], seed]
    def train(k):
        values = np.concatenate([get(s)[k] for s in row["parents"]])
        return values.reshape(-1, values.shape[-1])
    saved = archive(batch, row["id"], "fitted.npz", row["model"])
    learned = scoring.fit(train("x"), train("y"))
    check(learned.keys() == saved.keys() and all(
          np.allclose(saved[k], v, rtol=1e-9, atol=1e-11) for k, v in learned.items()), "regression replay")
    masks = scoring.subsets()
    check(row["subsets"] == len(masks) and set(row["scored"]) == set(map(str, j["test"])), "test subjects")
    for s in j["test"]:
        d = get(s)
        check(len(row["scored"][str(s)]) == transfer.WINDOWS, "validation windows")
        for i, results in enumerate(row["scored"][str(s)]):
            pred = scoring.predict(saved, d["x"][i])
            cost = scoring.evaluate(masks, *(d[k][i] for k in ("constant", "linear", "quad")))
            values = dict(random=cost.mean(), post=cost.min())
            # Look up a score in the full table rather than evaluating the chosen roster separately.
            for key, scores in {"energy": pred[:, 0], "exchange": pred[:, 1], "reverse": -pred[:, 1],
                                "mechanical": d["risk"][i]}.items():
                chosen = np.argsort(-scores, kind="stable")[:scoring.QUOTA]
                index, = np.flatnonzero(masks[:, chosen].sum(1) == scoring.QUOTA)
                values[key] = cost[index]
            check(values.keys() == results.keys() and all(
                math.isclose(v, results[k], abs_tol=1e-9, rel_tol=1e-11) for k, v in values.items()),
                "validation roster cost")


def transfer_inputs(batch, rows):
    labels, models, stats = {}, {}, {}
    for name in transfer.ROBOTS:
        stats[name] = dict(negative=0, sensitivity=[])
    for key, row in rows.items():
        j = row["job"]
        if j["kind"] != "label":
            continue
        robot = j["robot"]
        values = archive(batch, key, "labels.npz", row["sha256"])
        labels[robot, j["age"], j["seed"]] = values
        negative, sensitivity = label_check(values, row["rows"])
        stats[robot]["negative"] += negative
        stats[robot]["sensitivity"].extend(sensitivity)
    for v in stats.values():
        s = v.pop("sensitivity")
        v.update(tests=len(s), labelled_worlds=len(s)//3*transfer.WINDOWS*scoring.WORLD,
                 same_sign=[sum(x["same_sign"][i] for x in s) for i in range(2)],
                 common_top=sum(x["top_common"] for x in s),
                 common_optimum=sum(x["minimizers_common"] for x in s),
                 regret025=statistics.mean(x["loss_at_025"] for x in s),
                 regret050=statistics.mean(x["loss_at_050"] for x in s))
    for row in rows.values():
        j = row["job"]
        if j["kind"] == "fit":
            refit(batch, row, labels)
            models[j["robot"], j["age"], j["target_group"]] = row["model"]
    totals = Counter()
    for row in rows.values():
        if row["job"]["kind"] == "train":
            totals.update(train_record(batch, row, models))
    check(len(labels) == 72 and len(models) == 12 and totals["runs"] == 168, "study coverage")
    return dict(counts=dict(totals), fits=len(models), windows=len(labels)*transfer.WINDOWS, reference=stats)


def ranking_digest(scores):
    import numpy as np
    check(scores.shape == (512,) and np.isfinite(scores).all(), "finite world ranking")
    mask = np.zeros(512, dtype=np.bool_)
    mask[np.argsort(-scores, kind="stable")[:horizon.ROSTER]] = True
    return hashlib.sha256(mask.tobytes()).hexdigest()


def branch_check(raw, current, result, suffixes):
    import numpy as np
    n = horizon.REPS
    check(raw.shape == (n, len(horizon.DURATIONS), 512) and (raw[:, 0] == raw[0, 0]).all(),
          "future-dependent first action")
    check(current.shape == (len(horizon.CONTROLS), 512) and len(result["history"]) ==
          len(result["optimization"]) == n, "continuations")
    target = forecast.shares(raw[:, -1])
    scores = dict(zip(horizon.CONTROLS, current.astype(float), strict=True))
    for j, k in enumerate(horizon.DURATIONS):
        source = forecast.shares(raw[:, j])
        # Leave each future out, including the normalization and the ranking.
        same, other = [], []
        for i in range(n):
            same.append(forecast.hit(target[i], source[i], horizon.ROSTER))
            held = np.delete(source, i, axis=0).mean(0)
            other.append(forecast.hit(target[i], held, horizon.ROSTER))
        record = dict(same_horizon=forecast.repeated(raw[:, j], horizon.ROSTER, scores),
                      full_same=float(np.mean(same)), full_other=float(np.mean(other)))
        numerics(record, result["forecast"][str(k)])
    means = {a: [] for a in horizon.COMPARE}
    for i, (q, trace) in enumerate(zip(result["optimization"], result["history"], strict=True)):
        check(trace["suffix"] not in suffixes and i == q["index"], "recycled suffix")
        suffixes.add(trace["suffix"])
        check([trace[k]["substeps"] for k in ("high", "low", "periodic")] == [1638400, 327680, 655360]
              and (trace["mixed_check"]["substeps"] == 655360 if i == 0 else trace["mixed_check"] is None),
              "continuation budgets")
        tests = dict(**scores, post=target[i], early=raw[i, 0], cross=np.delete(target, i, axis=0).mean(0))
        check({k: ranking_digest(v) for k, v in tests.items()} == q["masks"], "unmatched order or roster")
        check(len(q["order"]) == horizon.ORDERS, "optimization orders")
        for order in q["order"]:
            check(order.keys() == means.keys(), "control methods")
            for arm, values in order.items():
                means[arm].append(values)
    for arm, rows in means.items():
        check(all(row.keys() == rows[0].keys() for row in rows), "optimizer metrics")
        numerics({k: float(np.mean([x[k] for x in rows])) for k in rows[0]}, result["average"][arm])


def horizon_inputs(batch, rows):
    suffixes = set()
    probes = {}
    for key, row in rows.items():
        if row["job"]["kind"] != "probe":
            continue
        data = archive(batch, key, "branches.npz", row["branches"])
        check(row["columns"] == list(horizon.CONTROLS) and
              set(row["results"]) == set(map(str, horizon.WINDOWS)), "column identity")
        for t in horizon.WINDOWS:
            branch_check(data[f"energy_{t}"], data[f"causal_{t}"], row["results"][str(t)], suffixes)
        probes[key] = row
    check(len(probes) == 24 and len(suffixes) == 576, "continuation coverage")
    return probes, dict(probes=len(probes), starts=len(probes)*len(horizon.WINDOWS),
                        unique_suffixes=len(suffixes), rosters=len(suffixes)*(len(horizon.CONTROLS)+3),
                        optimizer_comparisons=len(suffixes)*len(horizon.COMPARE)*horizon.ORDERS)


def run(base, name):
    batch = Batch(base, name)
    check(name in ("transfer27", "horizon27"), "unsupported study")
    check(all(state == "done" for state in batch.states.values()), "retain original incomplete result")
    for key, s in batch.states.items():
        check(batch.item(f"state/{key}.json")["state"] == s, "terminal state "+key)
    rows = {k: batch.receipt(k) for k in batch.states}
    signed = rows.pop("report")
    check(set(signed["job"]["after"]) == rows.keys(), "aggregate dependencies")
    actual = batch.item("runs/report/comparison.json")
    check({k: signed[k] for k in actual} == actual, "aggregate receipt")
    if name == "transfer27":
        audit = transfer_inputs(batch, rows)
        expected = transfer.report(batch.top, signed["job"])
    else:
        probes, audit = horizon_inputs(batch, rows)
        expected = dict(**horizon.aggregate(probes), states={"done": len(rows)})
    # Normalize numeric object keys across the JSON boundary. Preserve the original report.
    diffs = numerics(json.loads(json.dumps(expected, allow_nan=False)), actual)
    # ZIP stores the same JSON without the ledger's final newline.
    canonical = (json.dumps(batch.files, sort_keys=True)+"\n").encode()
    manifest = hashlib.sha256(canonical).hexdigest()
    check(not batch.ledger or manifest == batch.ledger["members"], "manifest serialization")
    return dict(source=name, inputs=batch.info(), report=actual, audit=audit,
                members_sha256=manifest,
                receipt_sha256=batch.files["receipts/report.json"]["sha256"],
                comparison_sha256=batch.files["runs/report/comparison.json"]["sha256"],
                tiny_report_float_differences=diffs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=("transfer27", "horizon27"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = run(args.directory, args.name)
    with args.output.open("x", encoding="utf8", newline="\n") as f:
        json.dump(result, f, sort_keys=True, separators=(",", ":"), allow_nan=False)
        f.write("\n")
