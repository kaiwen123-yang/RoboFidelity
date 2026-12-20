"""CPU-only replay of variable Go2 high-fidelity budgets on paired shadow probes."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import zipfile

import numpy as np


FIXED = ("random", "event", "td", "outcome", "guard")
ARMS = ("high", *sorted(["coarse", "loose"] + [f"{a}_{m}" for a in "NL" for m in FIXED]))
SEEDS = {"c01": list(range(941001, 941009)), "c02": list(range(941009, 941017))}
STEPS = (128, 384)
FAMILIES = {"L": "Q", "N": "T"}
FIELDS = "move stop restart tilt fall limit exchange locked position lateral".split()
INDICES = list(range(0, 160, 8))
WHOLE = [j for j in range(39) if j not in (22, 35, 36)]
PHYS = [9, 11, 12, 13, 16, 17, 18, 19, 26, 27, 28, 29, 30, 31, 32, 33]
GRID = np.arange(65) / 64
TARGETS = (0, .10, .25, .50, .75, 1.)
EMIT = ("dynamic", "dynamic25", "pooled25")
ROOT = Path(__file__).resolve().parents[1]
DESIGN = "3d4975e6049486cb489a33e94afdaffe4964dff157a88d27e4c0a19da79234eb"


def check(ok, label):
    if not ok:
        raise ValueError(label)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path, obj):
    raw = json.dumps(obj, allow_nan=False, separators=(",", ":"), sort_keys=True) + "\n"
    with path.open("x", encoding="utf8", newline="\n") as stream:
        stream.write(raw)


def components(raw, ref):
    d = raw.astype(float) - ref
    pos = np.maximum(d, 0)
    return np.stack([pos[..., 0] + 2.5 * abs(d[..., 8]),
                     pos[..., 1] + np.maximum(-d[..., 7], 0),
                     pos[..., 2],
                     10 * (abs(d[..., 3]) + abs(d[..., 9])) + 4 * (pos[..., 4] + pos[..., 5]),
                     abs(d[..., 6])], -1)


def extract(z, axis, unit, receipt):
    # Actual first-action interventions, scored against the same finer continuation.
    ref = z[FAMILIES[axis]]
    raw = np.stack([components(z[k], ref) for k in (axis, "H")], 1)
    magnitude = z[axis + "_magnitude"].astype(float)
    check(raw.shape == (320, 2, 16, 5) and np.allclose(raw.mean(2), magnitude, rtol=2e-6, atol=1e-8),
          "archived component mismatch")
    cost = np.log1p(magnitude / unit).clip(0, 8)
    tail = np.log1p(raw[:, :, 8:].mean(2) / unit).clip(0, 8).mean(-1)
    loss = cost.mean(-1)
    check(abs(loss[:, 0].mean() - receipt["all_low"]) < 1e-6 and
          abs(loss[:, 1].mean() - receipt["all_high"]) < 1e-6, "endpoints")
    masks = {}
    for key in FIXED:
        mask = z[f"{axis}_{key}_mask"]
        check(mask.dtype == bool and mask.shape == (20, 16) and (mask.sum(1) == 4).all(), "fixed mask")
        check(abs(np.where(mask.ravel(), loss[:, 1], loss[:, 0]).mean() - receipt[key]) < 1e-6,
              "registered comparison")
        masks[key] = mask
    x = z["features"].astype(float)
    check(x.shape == (320, 39) and np.isfinite(x).all(), "features")
    return dict(x=x, cost=cost, tail=tail, tiers=x[:, 0] * 2 + x[:, 1],
                opportunity=(ref[:, :, 6] != 0).any(1), old=z[axis + "_task"].astype(float), **masks)


def severity(final):
    check(sum(final[k] for k in ("passed", "before", "settle", "restart", "exchange", "unfinished")) == 960,
          "E12 denominator")
    return [final["before"] / 960, final["settle"] / 960, final["restart"] / 960,
            max(final["unfinished"] / 960, final["fall"] / 1152), final["exchange"] / 960]


def panel(base, block, update, sources):
    design = read(base / "design.json")
    model = read(base / "models/local.json")["models"]
    rows = {a: [] for a in FAMILIES}
    risks = []
    for arm in ARMS:
        wave = f"{block}-{arm}"
        name = f"{wave}-probe{update}"
        archive = base / "bundles" / (name + ".zip")
        record = base / "checks" / (name + ".json")
        report = read(record)
        check(report["archive"] == sha(archive) and report["design"] == DESIGN and
              report["step"] == update and report["wave"] == wave and
              design["waves"][wave]["seeds"] == SEEDS[block], "probe binding")
        sources[name] = dict(archive=report["archive"], check=sha(record))
        if block == "c01":
            path = base / "analysis" / (wave + ".json")
            final = read(path)["scores"]["512"]["rows"]
            sources[wave] = sha(path)
        with zipfile.ZipFile(archive) as z:
            prefix = f"shadow/{wave}-{update}/"
            check(len(set(z.namelist())) == len(z.namelist()) == 25, "archive members")
            for seed in SEEDS[block]:
                key = f"{seed}-{update}-1"
                stem = prefix + "evidence/" + key
                meta = json.loads(z.read(stem + ".json"))
                parent = json.loads(z.read(prefix + "receipts/" + key + ".json"))
                payload = z.read(stem + ".npz")
                rec = report["seeds"][str(seed)]
                check(meta["file"] == hashlib.sha256(payload).hexdigest() and meta["wave"] == wave and
                      meta["model"] == design["local"] and meta["update"] == update and meta["seed"] == seed and
                      meta["snapshot"] == rec["checkpoint"] == parent["checkpoint"]["checkpoint"] and
                      meta["parent"] == parent["file"] and not parent["warnings"] and
                      meta["indices"] == INDICES and meta["horizon"] == 16 and meta["fields"] == FIELDS,
                      "probe identity")
                with np.load(io.BytesIO(payload), allow_pickle=False) as data:
                    for axis in FAMILIES:
                        unit = np.array(model[axis]["unit"][:5])
                        rows[axis].append(extract(data, axis, unit, rec[axis]))
                if block == "c01":
                    risks.append(severity(final[str(seed)]))
    result = {}
    for axis, records in rows.items():
        result[axis] = {k: np.stack([r[k] for r in records]) for k in records[0]}
        if block == "c01":
            result[axis]["risk"] = np.asarray(risks)
    return result


def regress(x, y, columns):
    flat = x[..., columns].reshape(-1, len(columns))
    avg = flat.mean(0)
    sd = flat.std(0).clip(.001)
    z = ((flat - avg) / sd).clip(-5, 5)
    design = np.column_stack((z, z * z))
    center = design.mean(0)
    design -= center
    labels = y.reshape(len(flat), -1)
    prior = labels.mean(0)
    beta = np.linalg.solve(design.T @ design + .002 * len(flat) * np.eye(design.shape[1]),
                           design.T @ (labels - prior))
    # Preserve the between-policy and between-tick level needed by a shared threshold.
    return dict(columns=columns, mean=avg.tolist(), sd=sd.tolist(), beta=beta.tolist(),
                intercept=(prior - center @ beta).tolist())


def infer(x, model):
    z = ((x[..., model["columns"]] - model["mean"]) / model["sd"]).clip(-5, 5)
    beta = np.asarray(model["beta"])
    n = z.shape[-1]
    return model["intercept"] + z @ beta[:n] + (z * z) @ beta[n:]


def decide(x, head, level=None):
    """One score and one comparison per world. No batch context or future observations."""
    index = head["selected"] if level is None else level
    score = infer(x, head["whole"])[..., 0]
    return threshold(score, index, head["thresholds"]["learn"])


def threshold(score, index, cuts):
    check(0 <= index <= 64, "threshold index")
    if index in (0, 64):
        return np.full(score.shape, index == 64, dtype=bool)
    return score >= cuts[index]


def learn(rows, keep):
    x = rows["x"][keep]
    d = rows["cost"][keep, :, 0] - rows["cost"][keep, :, 1]
    weighted = (d * (1 + 3 * rows["risk"][keep, None, :])).mean(-1)
    unweighted = d.mean(-1)
    whole = regress(x, np.stack([weighted, unweighted], -1), WHOLE)
    physical = regress(x, unweighted, PHYS)
    return dict(whole=whole, physical=physical)


def scores(rows, head, keep):
    x = rows["x"][keep]
    full = infer(x, head["whole"])
    return dict(learn=full[..., 0], plain=full[..., 1],
                physical=infer(x, head["physical"])[..., 0], old=rows["old"][keep])


def cutoffs(values):
    return [None, *np.quantile(values, 1 - GRID[1:-1]).tolist(), None]


def curve(score, cuts, loss):
    # Fold-specific thresholds. OOF rates are empirical, not forced to nominal quotas.
    values = []
    for i in range(len(GRID)):
        pick = threshold(score, i, cuts)
        values.append([pick.mean(), np.where(pick, loss[..., 1], loss[..., 0]).mean()])
    return np.asarray(values)


def choose(points, limit):
    feasible = np.flatnonzero(points[:, 1] <= limit + 1e-12)
    if not len(feasible):
        return None
    return int(feasible[np.argmin(points[feasible, 0])])


def calibrate(rows):
    # Eight entire held-out seeds within c01, each with all 13 policies.
    ids = np.tile(np.arange(8), len(ARMS))
    loss = rows["cost"].mean(-1)
    folds = []
    for j in range(8):
        train = ids != j
        model = learn(rows, train)
        fit_scores = scores(rows, model, train)
        valid_scores = scores(rows, model, ~train)
        folds.append({k: curve(v, cutoffs(fit_scores[k]), loss[~train]) for k, v in valid_scores.items()})
    all_rows = slice(None)
    model = learn(rows, all_rows)
    model["thresholds"] = {k: cutoffs(v) for k, v in scores(rows, model, all_rows).items()}
    model["oof"] = {}
    low, high = loss.mean((0, 1))
    for key in folds[0]:
        points = np.array([f[key] for f in folds])
        avg = points.mean(0)
        targets = []
        for q in TARGETS:
            cap = (1 - q) * low + q * high
            idx = choose(avg, cap)
            targets.append(dict(q=q, cap=cap, index=idx,
                                by_seed=None if idx is None else points[:, idx].tolist()))
        model["oof"][key] = dict(curve=avg.tolist(), targets=targets)
    model["selected"] = model["oof"]["learn"]["targets"][TARGETS.index(.25)]["index"]
    check(model["selected"] is not None, "no feasible endpoint")
    return model


def rank(score):
    order = np.argsort(-score, axis=-1, kind="stable")
    return np.argsort(order, axis=-1)


def pooled(score):
    check(score.shape == (len(ARMS) * 8, 20, 16), "group layout")
    batches = score.reshape(-1, 8, 20, 16).transpose(0, 2, 1, 3).reshape(-1, 20, 128)
    mask = rank(batches) < 32
    return mask.reshape(-1, 20, 8, 16).transpose(0, 2, 1, 3).reshape(score.shape)


def event_expected(event, k):
    """Exact conditional inclusion probabilities for exchange, lock, ordinary tiers."""
    remaining = np.broadcast_to(np.asarray(k, float), (*event.shape[:-1], 1)).copy()
    result = np.zeros_like(event, dtype=float)
    for tier in (3, 2, 1, 0):
        eligible = event == tier
        n = eligible.sum(-1, keepdims=True)
        result += eligible * (remaining / n.clip(1)).clip(0, 1)
        remaining -= n
    return result


def protected(score, event, k, fraction):
    # Tied oversubscribed events are exchangeable. If all fit, protect them first.
    mandatory = event > 0
    core = event_expected(event, k) * mandatory
    free = np.maximum(k - mandatory.sum(-1, keepdims=True), 0)
    directed = rank(np.where(mandatory, -np.inf, score)) < np.floor(free * fraction)
    left = free - directed.sum(-1, keepdims=True)
    pool = ~mandatory & ~directed
    return core + directed + pool * (left / pool.sum(-1, keepdims=True).clip(1))


def schedules(axis, update, methods):
    for method in EMIT:
        for j, k in enumerate(methods[method].sum(-1)):
            seed = SEEDS["c02"][j % 8]
            wave = "c02-" + ARMS[j // 8]
            yield dict(block="c02", family=axis, update=update, method=method, seed=seed,
                       wave=wave, policy_id=f"{wave}/{seed}", k16=k.tolist(), k512=(32 * k).tolist())


def replay(rows, head):
    raw = scores(rows, head, slice(None))
    pred = {k: x.reshape(-1, 20, 16) for k, x in raw.items()}
    score = pred["learn"]
    event = rows["tiers"].reshape(score.shape)
    dynamic = decide(rows["x"], head).reshape(score.shape)
    k = dynamic.sum(-1, keepdims=True)
    methods = {name: rows[name] for name in FIXED}
    methods.update(dynamic=dynamic, dynamic25=decide(rows["x"], head, 16).reshape(score.shape),
                   pooled25=pooled(score), uniform25=np.full(score.shape, .25),
                   low=np.zeros(score.shape), high=np.ones(score.shape),
                   events_only=event > 0, event25=event_expected(event, 4),
                   protected25=protected(score, event, 4, 1.), covered25=protected(score, event, 4, .5),
                   same_uniform=np.broadcast_to(k / 16, score.shape), same_event=event_expected(event, k),
                   same_protected=protected(score, event, k, 1.), same_covered=protected(score, event, k, .5))
    for key, value in pred.items():
        r = rank(value)
        methods[f"fixed_{key}"] = r < 4
        methods[f"same_{key}"] = r < k
        idx = head["oof"][key]["targets"][TARGETS.index(.25)]["index"]
        methods[f"threshold_{key}"] = threshold(value, idx, head["thresholds"][key])
    delta = (rows["cost"][:, :, 0] - rows["cost"][:, :, 1]).mean(-1).reshape(score.shape)
    methods["oracle_same"] = rank(delta) < k
    methods["oracle_any"] = delta > 0
    for name, p in methods.items():
        check(p.shape == score.shape and np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1,
              "probabilities " + name)
        if name.startswith("same_") or name == "oracle_same":
            check(np.allclose(p.sum(-1, keepdims=True), k), "tick budget " + name)
    check(np.array_equal(methods["same_learn"], dynamic), "threshold order")
    return methods, pred


def per_seed(a):
    return a.reshape(len(ARMS), 8, -1).mean((0, 2))


def describe(rows, p):
    p = p.reshape(-1, 320)
    loss = rows["cost"].mean(-1)
    low, high = loss[..., 0], loss[..., 1]
    actual = (1 - p) * low + p * high
    delta = actual - (.75 * low + .25 * high)
    paired = per_seed(delta)
    boot = np.random.default_rng(61220).integers(8, size=(10000, 8))
    gain = (low - high) * p
    event = rows["tiers"] > 0
    opportunity = rows["opportunity"]
    swap = rows["cost"][..., 4]
    contact = (1 - p) * swap[..., 0] + p * swap[..., 1]
    tail = rows["tail"]
    k = p.reshape(-1, 20, 16).sum(-1).round(10)
    bad = int(delta.mean(1).argmax())
    return dict(fraction=p.mean(), path=actual.mean(), tail=((1 - p) * tail[..., 0] + p * tail[..., 1]).mean(),
                saved=gain.clip(0).mean(), harm=(-gain).clip(0).mean(),
                event_recall=p[event].mean() if event.any() else None,
                conditional_swap=contact[opportunity].mean() if opportunity.any() else None,
                same_rate_random_gap=(actual - ((1 - p.mean()) * low + p.mean() * high)).mean(),
                vs_uniform25=delta.mean(), paired95=np.quantile(paired[boot].mean(1), [.025, .975]).tolist(),
                seeds_better=int((paired < -1e-12).sum()), seed_gap=paired.tolist(),
                seed_path=per_seed(actual).tolist(), seed_fraction=per_seed(p).tolist(),
                worst_policy=dict(arm=ARMS[bad // 8], seed=SEEDS["c02"][bad % 8],
                                  gap=delta[bad].mean(), rate=p[bad].mean()),
                k_min=float(k.min()), k_max=float(k.max()), zero_ticks=int((k == 0).sum()),
                full_ticks=int((k == 16).sum()))


def frontiers(rows, pred, head):
    loss = rows["cost"].mean(-1)
    low, high = loss[..., 0], loss[..., 1]
    result = {}
    for key, score in pred.items():
        points = curve(score.reshape(low.shape), head["thresholds"][key], loss)
        tests = []
        for item in head["oof"][key]["targets"]:
            q = item["q"]
            limit = (1 - q) * low.mean() + q * high.mean()
            idx = item["index"]
            tests.append(dict(q=q, limit=limit, index=idx, rate=None if idx is None else points[idx, 0],
                              gap=None if idx is None else points[idx, 1] - limit))
        result[key] = dict(curve=points.tolist(), tests=tests)
    event = rows["tiers"].reshape(-1, 20, 16)
    ordered = rank(pred["learn"])
    # Fixed and hindsight curves are diagnostic. No c02 cutoff becomes a deployed parameter.
    ideal = np.sort((low - high).ravel())[::-1]
    cumulative = np.r_[0., ideal.cumsum()] / len(ideal)
    result["oracle"] = [[q, low.mean() - cumulative[int(q * len(ideal))]] for q in GRID]
    result["fixed"] = []
    for k in range(17):
        def cost(p):
            return (low - p.reshape(low.shape) * (low - high)).mean()
        result["fixed"].append([k / 16, low.mean() * (1 - k / 16) + high.mean() * k / 16,
                                cost(event_expected(event, k)), cost(ordered < k),
                                cost(protected(pred["learn"], event, k, .5))])
    return result


def analyze(rows, head, axis, update):
    methods, pred = replay(rows, head)
    summary = {key: describe(rows, p) for key, p in methods.items()}
    # Rotate one policy in each group out and duplicate a neighbor, preserving target identity.
    score = pred["learn"]
    initial = methods["pooled25"]
    changed = []
    for i in range(8):
        replacement = score.reshape(-1, 8, 20, 16).copy()
        replacement[:, (i + 1) % 8] = replacement[:, (i + 2) % 8]
        perturbed = pooled(replacement.reshape(score.shape))
        changed.append(np.any(initial[i::8] != perturbed[i::8], axis=-1))
    dynamic = methods["dynamic"]
    k = dynamic.sum(-1)
    loss = rows["cost"].mean(-1)
    pick = dynamic.reshape(loss.shape[:2])
    path = np.where(pick, loss[..., 1], loss[..., 0])
    policies = [dict(wave="c02-" + ARMS[j // 8], seed=SEEDS["c02"][j % 8], fraction=pick[j].mean(),
                     path=path[j].mean(), uniform25=(.75 * loss[j, :, 0] + .25 * loss[j, :, 1]).mean(),
                     events=int((rows["tiers"][j] > 0).sum()), opportunity=int(rows["opportunity"][j].sum()))
                for j in range(len(pick))]
    group_k = k.reshape(-1, 8, 20).sum(1)
    analysis = dict(summary=summary, policies=policies, frontier=frontiers(rows, pred, head),
                    pooled_partner_changed=int(np.sum(changed)), ticks=int(k.size),
                    k_histogram=np.bincount(k.ravel(), minlength=17).tolist(),
                    group_k_histogram=np.bincount(group_k.ravel(), minlength=129).tolist())
    main = summary["dynamic"]
    print(axis, update, "threshold", head["selected"], "rate", main["fraction"], "delta",
          main["vs_uniform25"], "range", k.min(), k.max(), "pooled_changes", np.sum(changed), flush=True)
    return analysis, list(schedules(axis, update, methods))


def build(base, dest):
    check(os.environ.get("CUDA_VISIBLE_DEVICES") == "-1" and os.environ.get("CODEX_HOOK") == "0", "CPU only")
    check(sha(base / "design.json") == DESIGN and
          sha(base / "models/local.json") == read(base / "design.json")["local"], "frozen design")
    dest.mkdir(parents=True, exist_ok=True)
    sources = {"design": DESIGN, "model": sha(base / "models/local.json")}
    heads = {}
    for update in STEPS:
        rows = panel(base, "c01", update, sources)
        for axis in FAMILIES:
            key = f"{axis}{update}"
            heads[key] = calibrate(rows[axis])
            print("c01", key, heads[key]["selected"], flush=True)
    # Persist all c01 thresholds and regression weights before opening any c02 probe.
    write(dest / "heads.json", dict(schema="rf.speed.budget.heads.v1", program=sha(__file__),
                                    sources=sources, heads=heads, seeds=SEEDS["c01"]))
    heads = read(dest / "heads.json")["heads"]
    results, traces = {}, []
    for update in STEPS:
        rows = panel(base, "c02", update, sources)
        for axis in FAMILIES:
            key = f"{axis}{update}"
            results[key], records = analyze(rows[axis], heads[key], axis, update)
            traces.extend(records)
    write(dest / "schedule.json", dict(schema="rf.speed.budget.schedule.v1", indices=INDICES,
            heads=sha(dest / "heads.json"), mapping="k512=32*k16; hypothetical width only", schedules=traces))
    write(dest / "report.json", dict(schema="rf.speed.budget.report.v1", program=sha(__file__),
            heads=sha(dest / "heads.json"), schedule=sha(dest / "schedule.json"), seeds=SEEDS["c02"],
            sources=sources, results=results))
    verify(dest)


def verify(dest):
    report = read(dest / "report.json")
    trace = read(dest / "schedule.json")
    head = read(dest / "heads.json")
    check(report["program"] == head["program"] == sha(__file__) and
          report["heads"] == trace["heads"] == sha(dest / "heads.json") and
          report["schedule"] == sha(dest / "schedule.json"), "result binding")
    check(head["seeds"] == SEEDS["c01"] and report["seeds"] == SEEDS["c02"] and
          not any(k.startswith("c02") for k in head["sources"]), "split")
    check(len(trace["schedules"]) == 4 * len(EMIT) * 8 * len(ARMS) and trace["indices"] == INDICES,
          "schedule coverage")
    for axis in FAMILIES:
        for update in STEPS:
            key = f"{axis}{update}"
            data = report["results"][key]
            for method in EMIT:
                traces = [r for r in trace["schedules"] if
                          (r["family"], r["update"], r["method"]) == (axis, update, method)]
                for j, t in enumerate(traces):
                    wave = "c02-" + ARMS[j // 8]
                    seed = SEEDS["c02"][j % 8]
                    check(t["block"] == "c02" and t["wave"] == wave and t["seed"] == seed and
                          t["policy_id"] == f"{wave}/{seed}" and t["k512"] == [32 * k for k in t["k16"]],
                          "schedule identity")
                counts = np.array([t["k16"] for t in traces])
                check(counts.shape == (104, 20) and counts.dtype.kind == "i" and
                      counts.min() >= 0 and counts.max() <= 16 and
                      abs(counts.mean() / 16 - data["summary"][method]["fraction"]) < 1e-12,
                      "schedule counts")
                if method == "pooled25":
                    check((counts.reshape(-1, 8, 20).sum(1) == 32).all(), "pooled budget")
                if method == "dynamic":
                    check(np.bincount(counts.ravel(), minlength=17).tolist() == data["k_histogram"],
                          "histogram")
                    check(np.allclose(counts.mean(1) / 16, [r["fraction"] for r in data["policies"]]),
                          "policy rates")
            h = head["heads"][key]
            target = h["oof"]["learn"]["targets"][TARGETS.index(.25)]
            idx = choose(np.asarray(h["oof"]["learn"]["curve"]), target["cap"])
            s = data["summary"]
            check(h["selected"] == idx == target["index"] and
                  np.allclose([s["dynamic"]["fraction"], s["dynamic"]["path"]],
                              data["frontier"]["learn"]["curve"][idx]), "threshold binding")
            check(abs(np.mean([r["path"] for r in data["policies"]]) - s["dynamic"]["path"]) < 1e-12,
                  "policy path")
    print("validated", len(trace["schedules"]), "schedules")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--base", type=Path, help="read-only behave18 directory, omitted for local verification")
    cli.add_argument("--out", type=Path, default=ROOT / "data/speed20/budget")
    args = cli.parse_args()
    if args.base is None:
        verify(args.out)
    else:
        build(args.base, args.out)
