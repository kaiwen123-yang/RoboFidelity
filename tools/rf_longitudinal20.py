"""Retrospective whole-body Go2 test. Extract is read-only and emits JSON to stdout."""
import argparse
import hashlib
import io
import itertools
import json
from pathlib import Path
import zipfile

import numpy as np


HISTORY = ("mean_reward", "speed_mae", "abs_lateral", "heading_mae",
           "falls", "exchange_events", "locked_windows")
MOTION = ("spread", "command_radius", "control_change", "velocity", "tilt", "knee_delta")
FIELDS = ("move", "stop", "restart", "tilt", "fall", "limit", "exchange", "locked", "position", "lateral")
CHANNELS = ("move", "stop", "restart", "body", "exchange")
STEPS = (128, 384)
TARGETS = ("passed", "fall", "exchange", "full_no_exchange")
DENOM = np.array([960, 1152, 960, 960])
SEEDS = list(range(941001, 941017))
AXES = (("N", "T"), ("L", "Q"))


def require(test, message):
    if not test:
        raise ValueError(message)


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def read_prefix(lines, step, forecast):
    require(len(lines) == step and all(r["update"] == i and r["policy_decisions"] == i*16384
            for i, r in enumerate(lines, 1)), "not a contiguous prefix")
    require(lines[-1]["checkpoint"]["sha256"] == forecast["checkpoint"], "stale forecast")
    history = forecast["inputs"]
    last = lines[-64:]
    for k in HISTORY:
        actual = np.mean([r[k] if k in r else r["counts"][k] for r in last])
        require(abs(actual - history[k]) < 1e-8, "history mismatch")
    earlier = lines[:64] if step == 128 else lines[128:192]

    def total(rows, name):
        return sum(r["counts"][name] for r in rows)

    sw, support = (total(last, k) for k in ("exchange_events", "supported"))
    ratios = [(v + 1) / (total(earlier, k) + 1)
              for v, k in ((sw, "exchange_events"), (support, "supported"))]
    return {"motion": {k: history[k] for k in HISTORY + MOTION},
            "support": dict(supported=support/(64*16384), swaps_per_support=sw/(support + 1),
                            contrast=np.mean([r["contrast"] for r in last]),
                            log_swap_ratio=np.log(ratios[0]), log_support_ratio=np.log(ratios[1]))}


def cost(v, ref, unit):
    d = v - ref
    p = np.maximum(d, 0)
    e = np.stack([p[..., 0] + 2.5*abs(d[..., 8]), p[..., 1] + np.maximum(-d[..., 7], 0),
                  p[..., 2], 10*abs(d[..., 3]) + 10*abs(d[..., 9]) + 4*(p[..., 4] + p[..., 5]),
                  abs(d[..., 6])], axis=-1)
    return [np.log1p(z.mean(1)/unit).clip(0, 8) for z in (e, e[:, 8:])]


def branch(data, model, receipt):
    """Summarize the same 320 pre-solve positions on every branch of a checkpoint."""
    x = data["features"].astype(float)
    paths = {k: data[k].astype(float) for k in "HNLTQ"}
    require(x.shape == (320, 39) and np.isfinite(x).all() and
            all(v.shape == (320, 16, 10) and np.isfinite(v).all() for v in paths.values()), "panel")
    h = paths["H"]
    event = (x[:, 0] + x[:, 1]) > 0
    state = dict(swap_candidate=x[:, 0].mean(), stop_candidate=x[:, 1].mean(),
                 unload=x[:, 2].mean(), loaded_feet=x[:, 31].mean(), load_change=x[:, 32].mean(),
                 fore_hind=x[:, 33].mean(), left_right=x[:, 34].mean(), body_rate=x[:, 12].mean(),
                 joint_speed=x[:, 18].mean(), vertical_rms=np.sqrt(np.mean(x[:, 11]**2)))
    profile = {FIELDS[i]: h[..., i].mean() for i in range(10)}
    profile.update(tilt_q90=np.quantile(h[..., 3].max(1), .9),
                   lateral_q90=np.quantile(h[..., 9].max(1), .9),
                   swap_any=(h[..., 6].sum(1) > 0).mean())
    groups = dict(state=state, profile=profile, low={}, high={}, persist={}, timing={}, allocation={})
    for axis, reference in AXES:
        ref = paths[reference]
        unit = np.array(model[axis]["unit"][:5])
        low, low_tail = cost(paths[axis], ref, unit)
        high, high_tail = cost(h, ref, unit)
        for k, v in (("low", low), ("high", high)):
            require(abs(v.mean() - receipt[axis]["all_"+k]) < 1e-6, "original cost")
            groups[k].update({axis+"_"+c: r for c, r in zip(CHANNELS, v.mean(0))})
        tail = low_tail - high_tail
        groups["persist"].update({axis+"_"+c: r for c, r in zip(CHANNELS, tail.mean(0))})
        gain = (low - high).mean(1)
        post = tail.mean(1)
        delta = paths[axis] - ref
        bit = delta[..., 6]
        # Equal counts may still differ in time. Do not equate them with no error.
        q = dict(tail_benefit=np.maximum(post, 0).mean(), tail_harm=np.maximum(-post, 0).mean(),
                 swap_timing=((np.abs(bit).sum(1) > 0) & (bit.sum(1) == 0)).mean(),
                 swap_count=np.abs(bit.sum(1)).mean(), speed_net=np.abs(delta[..., 8].mean(1)).mean(),
                 speed_abs=np.abs(delta[..., 8]).mean())
        groups["timing"].update({axis+"_"+k: v for k, v in q.items()})
        # Expected event protection, exact uniform randomization inside each tie level.
        level = (2*x[:, 0] + x[:, 1]).reshape(20, 16)
        higher = (level[:, :, None] < level[:, None, :]).sum(-1)
        tied = (level[:, :, None] == level[:, None, :]).sum(-1)
        prob = np.clip((4-higher)/tied, 0, 1)
        require(np.allclose(prob.sum(1), 4), "event quota")
        prob = prob.ravel()
        q = dict(event_saved=np.mean((prob - .25)*gain), protected_fraction=np.mean(prob*event)/.25,
                 leftover_benefit=np.mean(~event*(1-prob)*np.maximum(gain, 0)),
                 leftover_harm=np.mean(~event*(1-prob)*np.maximum(-gain, 0)))
        groups["allocation"].update({axis+"_"+k: v for k, v in q.items()})
        # Keep the exposure denominator. A missing swap on all paths carries no bit cost.
        known = (ref[..., 6] > 0).any(1)
        occurred = (paths[axis][..., 6] > 0).any(1)
        n = int(known.sum())
        q = dict(any_swap=int((known | occurred).sum()), ref_swap=n,
                 low_sum=low[known, 4].sum(), high_sum=high[known, 4].sum(),
                 missed=int((known & ~occurred).sum()), extra=int((~known & occurred).sum()))
        groups.setdefault("observed", {}).update({axis+"_"+k: v for k, v in q.items()})
        # Secondary diagnostic. Smooth tiny denominators and flag zero exposure explicitly.
        cond = dict(active=n/320, absent=int(n == 0), low=q["low_sum"]/(n+1), high=q["high_sum"]/(n+1),
                    missed=q["missed"]/(n+1), extra=q["extra"]/(321-n))
        groups.setdefault("conditional", {}).update({axis+"_"+k: v for k, v in cond.items()})
    return groups


def panel(root, wave, step, record, design, model):
    name = f"{wave}-probe{step}"
    archive = root/"bundles"/(name+".zip")
    check = load(root/"checks"/(name+".json"))
    require(check["archive"] == digest(archive.read_bytes()) and check["design"] == record["design"]
            and check["wave"] == wave and check["step"] == step, "probe hash")
    forecast = record["forecasts"][str(step)]
    require(step <= forecast["at_update"] < 512 and forecast["created"] < record["clock"]["ended"]
            and forecast["step"] == step and forecast["model"] == design["forecast"], "forecast binding")
    out = {}
    with zipfile.ZipFile(archive) as z:
        require(len(z.namelist()) == len(set(z.namelist())) == 25, "archive members")
        folder = f"shadow/{wave}-{step}/"
        for seed in record["seeds"]:
            s = str(seed)
            tag = f"{seed}-{step}-1"
            path = folder+"evidence/"+tag
            meta = json.loads(z.read(path+".json"))
            parent = json.loads(z.read(folder+"receipts/"+tag+".json"))
            raw = z.read(path+".npz")
            ck = forecast["rows"][s]["checkpoint"]
            require(ck == check["seeds"][s]["checkpoint"] == meta["snapshot"] ==
                    parent["checkpoint"]["checkpoint"] == record["learners"][s]["checkpoints"][str(step)]["checkpoint"]
                    and meta["parent"] == parent["file"] and not parent["warnings"]
                    and meta["model"] == design["local"] and meta["file"] == digest(raw)
                    and meta["seed"] == seed and meta["wave"] == wave and meta["update"] == step
                    and meta["horizon"] == 16 and tuple(meta["fields"]) == FIELDS
                    and meta["indices"] == list(range(0, 160, 8)), "snapshot binding")
            with np.load(io.BytesIO(raw), allow_pickle=False) as data:
                out[seed] = branch(data, model, check["seeds"][s])
    return out, check["archive"]


def endpoints(root, wave, record, record_hash, programs):
    path = root/"scores"/(wave+"-512.json")
    score = path.read_bytes()
    timer = load(path.with_suffix(".time"))
    require(timer["rc"] == 0 and timer["wave"] == wave and timer["step"] == 512
            and timer["source"] == programs["tools/rf_behavior_eval.py"]
            and timer["score"] == digest(score), "evaluation receipt")
    summary = root/"analysis"/(wave+".json")
    reviewed = summary.exists()
    if reviewed:
        analysis = load(summary)
        audit = analysis["scores"]["512"]
        require(analysis["train"] == record_hash and audit["score"] == digest(score), "evaluation hash")
    final = json.loads(score)
    require(final["script"] == programs["tools/rf_six_evaluate.py"]
            and final["runner"] == programs["tools/rf_long_eval.py"]
            and final["locked_crosscheck"] == [0, 9, 18] and final["physics_steps"] == 552960000
            and final["matrix"] == load(root/"scores/c01-high-512.json")["matrix"], "E12 identity")
    require(final["update"] == 512 and final["method"] == record["method"] and final["solver"] == "fixed"
            and final["training_updates"] == 0 and final["worlds"] == 9216 and len(final["rows"]) == 24,
            "frozen E12")
    out = {}
    for seed in record["seeds"]:
        ck = record["learners"][str(seed)]["checkpoints"]["512"]
        rows = [r for r in final["rows"] if r["seed"] == seed]
        require(len(rows) == 3 and {r["panel"] for r in rows} == {"now", "lag30", "straight"}, "panels")
        passed = fall = exchange = full_no_exchange = 0
        for r in rows:
            require(all(r[k] == v for k, v in ck.items()) and len(r["reason"]) == 384 and
                    len(r["exchange"]) == 320 and r["update"] == 512, "policy")
            bits = {k: int.from_bytes(bytes.fromhex(v), "little") for k, v in r["mask"].items()}
            alive = sum((t == 600) << j for j, t in enumerate(r["first"][64:]))
            require(alive == bits["full"] and len(r["first"]) == 384 and
                    all((t == 600) == (k == 0) for t, k in zip(r["first"], r["reason"])), "survival")
            eligible = bits["full"]
            for k in ("before", "dense_settled", "speed", "progress", "position_ok"):
                eligible &= bits[k]
            require(all(v >= 0 for j, v in enumerate(r["exchange"]) if alive >> j & 1), "missing exchange")
            switched = sum((v > 0) << j for j, v in enumerate(r["exchange"]))
            require(eligible & switched == bits["exchange_joint"] and
                    (eligible & switched).bit_count() == r["strict"] and
                    sum(bool(x & 1) for x in r["reason"]) == r["all384"]["fall"], "gates")
            passed += (eligible & switched).bit_count()
            fall += sum(bool(x & 1) for x in r["reason"])
            exchange += (eligible & ~switched).bit_count()
            full_no_exchange += (bits["full"] & ~switched).bit_count()
        if reviewed:
            require([passed, fall, exchange] == [audit["rows"][str(seed)][k] for k in TARGETS[:3]], "label")
        out[seed] = [passed, fall, exchange, full_no_exchange]
    return out, digest(score)


def extract(root, shared):
    design = load(root/"design.json")
    model = load(root/"models/local.json")["models"]
    require(digest((root/"models/local.json").read_bytes()) == design["local"]
            and digest((root/"models/forecast.json").read_bytes()) == design["forecast"], "frozen models")
    doc = dict(schema="rf.longitudinal20.v1", design=digest((root/"design.json").read_bytes()),
               model=design["local"], targets=TARGETS, columns={}, sources={}, rows=[])
    arms = sorted(set(design["discovery_arms"]) - ({"high"} if shared else set()))
    for block in (1, 2):
        for arm in arms:
            wave = f"c{block:02d}-{arm}"
            raw = (root/"records"/(wave+".json")).read_bytes()
            record = json.loads(raw)
            require(record["design"] == doc["design"] and record["method"] == arm and
                    record["seeds"] == design["waves"][wave]["seeds"] == SEEDS[8*(block-1):8*block]
                    and record["clock"]["rc"] == 0 and record["total_decisions"] == 67108864, "training")
            refs = doc["sources"][wave] = dict(record=digest(raw))
            snapshots = {}
            for step in STEPS:
                snapshots[step], refs[str(step)] = panel(root, wave, step, record, design, model)
            features = {}
            for seed in record["seeds"]:
                path = root/"run"/wave/str(seed)/"progress.jsonl"
                require(digest(path.read_bytes()) == record["logs"][str(seed)], "log hash")
                with path.open("rb") as f:
                    lines = [next(f) for _ in range(384)]
                v = features[seed] = {}
                for step in STEPS:
                    forecast = record["forecasts"][str(step)]["rows"][str(seed)]
                    data = read_prefix([json.loads(r) for r in lines[:step]], step, forecast)
                    data.update(snapshots[step][seed])
                    for group, values in data.items():
                        cols = doc["columns"].setdefault(group, list(values))
                        require(cols == list(values), "feature names")
                    v[str(step)] = {g: [round(float(t), 12) for t in values.values()] for g, values in data.items()}
            labels, refs["score512"] = endpoints(root, wave, record, refs["record"], design["programs"])
            for seed in record["seeds"]:
                doc["rows"].append(dict(arm=arm, seed=seed, x=features[seed], y=labels[seed]))
    return doc


# Every matrix is indexed by training seed, treatment arm, then feature.
BASE = ("motion", "support", "state", "profile")
EXTRA = ("low", "high", "persist", "timing", "allocation")
MODELS = dict(prior=(), motion=BASE[:1], support=BASE[:2], body=BASE,
              low=BASE+("low",), high=BASE+("high",), tail=BASE+("persist", "timing"),
              conditional=BASE+("conditional",), physics=BASE+EXTRA)


def matrices(doc, arms):
    rows = {(r["seed"], r["arm"]): r for r in doc["rows"] if r["arm"] in arms}
    require(len(rows) == len(SEEDS)*len(arms), "incomplete grid")
    grid = [[rows[s, a] for a in arms] for s in SEEDS]
    y = np.array([[v["y"] for v in row] for row in grid])/DENOM
    require(((y >= 0) & (y <= 1)).all(), "labels")
    x = {}
    for step in ("128", "384"):
        x[step] = {}
        for group, cols in doc["columns"].items():
            values = np.array([[v["x"][step][group] for v in row] for row in grid])
            require(values.shape == (*y.shape[:2], len(cols)) and np.isfinite(values).all(), "features")
            x[step][group] = values
    return x, y


def design(x, steps, groups, cols):
    # The protected fraction depends on pre-solve state only. Keep it descriptive.
    def take(step, group):
        keep = [not k.endswith("protected_fraction") for k in cols[group]]
        return x[step][group][..., keep]
    return np.concatenate([take(t, g) for g in groups for t in steps], axis=2)


def fit_predict(a, y, train, test, start=None):
    require(not set(train) & set(test), "overlapping training seed")
    mean = y[train].mean(0)
    if a is None:
        return np.broadcast_to(mean, y[test].shape), None
    center = a[train].mean(0)
    scale = (a[train] - center).std(axis=(0, 1)).clip(1e-6)
    z = ((a-center)/scale).clip(-4, 4)
    u = z[train].reshape(-1, z.shape[-1])
    v = (y[train]-mean).reshape(-1, y.shape[-1])
    beta = np.linalg.solve(u.T@u + .5*len(u)*np.eye(u.shape[1]), u.T@v)
    pred = (mean+z[test]@beta).clip(0, 1)
    if start is None:
        return pred, None
    direct = mean + z[test, :, :start]@beta[:start]
    indirect = z[test, :, start:]@beta[start:]
    # Keep each seed's entire matrix of intervention features intact. No train/test mix.
    swapped = (direct[:, None] + indirect[None, :]).clip(0, 1)
    loss = 100*np.abs(swapped-y[test, None]).mean(2)
    i = np.arange(len(test))
    require(np.allclose(loss[i, i], 100*abs(pred-y[test]).mean(1)), "identity assignment")
    perms = np.array(list(itertools.permutations(i)))
    deranged = perms[(perms != i).all(1)]
    null = loss[i, deranged].mean(1)
    actual = loss[i, i].mean(0)
    return pred, dict(n=len(deranged), mean=null.mean(0), p025=np.quantile(null, .025, axis=0),
                      p975=np.quantile(null, .975, axis=0), no_worse=(null <= actual+1e-12).mean(0))


def paired(delta):
    # Fixed predictions, resample training seed identities jointly over all arms.
    n = len(delta)
    rng = np.random.default_rng(20261220)
    draws = delta[rng.integers(0, n, size=(10000, n))].mean(1)
    omit = (delta.sum(0)-delta)/(n-1)
    return dict(mean=delta.mean(0), improved=(delta < 0).sum(0),
                ci95=np.quantile(draws, [.025, .975], axis=0), omit=[omit.min(0), omit.max(0)],
                by_seed=delta)


def evaluate(x, y, steps, arms, columns, split):
    if split == "c01_to_c02":
        folds = [(list(range(8)), list(range(8, 16)))]
    elif split == "loso":
        folds = [([j for j in range(16) if j != i], [i]) for i in range(16)]
    else:
        raise ValueError("split")
    test_ids = [i for _, test in folds for i in test]
    out = dict(seeds=[SEEDS[i] for i in test_ids], mae={}, width={}, contrast_mae={})
    err, predictions = {}, {}
    truth = y[test_ids]
    j, k = np.triu_indices(len(arms), 1)
    for mode, groups in MODELS.items():
        a = design(x, steps, groups, columns) if groups else None
        out["width"][mode] = 0 if a is None else a.shape[-1]
        run = []
        for train, test in folds:
            control = mode in ("physics", "conditional") and split == "c01_to_c02"
            start = out["width"]["body"] if control else None
            values, shuffled = fit_predict(a, y, train, test, start)
            if shuffled:
                out.setdefault("wrong_seed", {})[mode] = shuffled
            run.append(values)
        predictions[mode] = pred = np.concatenate(run)
        residual = 100*(pred - truth)
        err[mode] = abs(residual)
        out["mae"][mode] = err[mode].mean((0, 1))
        out["contrast_mae"][mode] = abs(residual[:, j] - residual[:, k]).mean((0, 1))
    out["paired"] = {a+"_minus_"+b: paired((err[a]-err[b]).mean(1))
                     for a, b in (("physics", "body"), ("physics", "motion"), ("body", "motion"),
                                  ("conditional", "body"), ("tail", "body"))}
    out["physics_minus_body_by_arm"] = dict(zip(arms, (err["physics"]-err["body"]).mean(0)))
    return out, predictions


def classification(flag, y, seeds):
    positive = {"success_lt_half": y[..., 0] < .5, "fall_ge_half": y[..., 1] >= .5,
                "exchange_ge_half": y[..., 2] >= .5, "full_no_exchange_ge_half": y[..., 3] >= .5}
    out = dict(flagged=int(flag.sum()), seeds=[s for s, m in zip(seeds, flag) if m.any()])
    for k, truth in positive.items():
        out[k] = dict(tp=int((truth & flag).sum()), positives=int(truth.sum()))
    return out


def group_stats(take, key, mask, costs):
    def observed(name):
        return take("observed", key[0]+"_"+name)[mask]
    ref = int(observed("ref_swap").sum())
    n = int(observed("any_swap").sum())
    return dict(mean=costs[mask].mean(), active=n, total=320*int(mask.sum()),
                conditional=320*costs[mask].sum()/n if n else None,
                ref=ref, missing_ref=int((observed("ref_swap") == 0).sum()),
                ref_low=observed("low_sum").sum()/ref if ref else None,
                ref_high=observed("high_sum").sum()/ref if ref else None,
                missed=int(observed("missed").sum()), extra=int(observed("extra").sum()))


def alerts(x, y, cols, arms):
    def take(group, key):
        return x["384"][group][..., cols[group].index(key)]
    result = {}
    for group, key in (("state", "swap_candidate"), ("support", "supported"), ("motion", "exchange_events"),
                       ("profile", "swap_any"), ("low", "N_exchange"), ("low", "L_exchange")):
        values = take(group, key)
        for q in ((.05, .10, .20) if key == "swap_candidate" else (.10,)):
            cut = float(np.quantile(values[:8], q))
            result[f"{key}_q{round(q*100)}"] = (cut, values <= cut)
    result["old_ratio"] = (.5, take("support", "log_swap_ratio") < np.log(.5))
    blocks = {}
    for name, (cut, flag) in result.items():
        blocks[name] = dict(cut=cut, c01=classification(flag[:8], y[:8], SEEDS[:8]),
                            c02=classification(flag[8:], y[8:], SEEDS[8:]))
    flags = result["swap_candidate_q10"][1]
    examples = []
    for i, seed in enumerate(SEEDS):
        for j, arm in enumerate(arms):
            if not flags[i, j] and max(y[i, j, 2:]) < .5:
                continue
            examples.append(dict(seed=seed, arm=arm, flagged=bool(flags[i, j]),
                                 opportunities=round(320*take("state", "swap_candidate")[i, j]),
                                 support_pct=100*take("support", "supported")[i, j],
                                 exchange_ratio=np.exp(take("support", "log_swap_ratio")[i, j]),
                                 outcome=np.rint(y[i, j]*DENOM).astype(int)))
    profile = {}
    for key in ("N_exchange", "L_exchange"):
        v = take("low", key)
        profile[key] = {"flagged": group_stats(take, key, flags, v),
                        "unflagged": group_stats(take, key, ~flags, v)}
        for axis, keys in enumerate((SEEDS, arms)):
            paired_groups = {}
            for j, k in enumerate(keys):
                here = (np.arange(len(keys)) == j).reshape((-1, 1) if axis == 0 else (1, -1))
                if (here & flags).any() and (here & ~flags).any():
                    paired_groups[str(k)] = dict(flagged=group_stats(take, key, here & flags, v),
                                                 unflagged=group_stats(take, key, here & ~flags, v))
            profile[key][("by_seed", "by_method")[axis]] = paired_groups
    return dict(alerts=blocks, flags_or_severe=examples, low_error=profile)


def exposure(x, cols):
    result = {}
    for step in x:
        q = x[step]
        values = {}
        for group in ("allocation", "timing", "persist", "low", "high"):
            values[group] = dict(zip(cols[group], q[group].mean((0, 1))))
        values["local_high_falls"] = int(round(q["profile"][..., cols["profile"].index("fall")].sum()*5120))
        result[step] = values
    return result


def normalize(obj):
    if isinstance(obj, np.ndarray):
        return normalize(obj.tolist())
    if isinstance(obj, dict):
        return {k: normalize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [normalize(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return round(float(obj), 7)
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def analyze(folder, check):
    raw = (folder/"panel.json").read_bytes()
    doc = json.loads(raw)
    require(tuple(doc["targets"]) == TARGETS and len(doc["rows"]) == len(doc["sources"])*8, "format")
    # Independent links to the previously frozen 25-wave evidence.
    root = Path(__file__).resolve().parents[1]
    require(digest((root/"data/behavior/design.json").read_bytes()) == doc["design"] and
            digest((root/"data/behavior/models/local.json").read_bytes()) == doc["model"], "frozen inputs")
    old = load(root/"data/audit20/go2.json")
    lookup = {(r["seed"], r["arm"]): r for r in doc["rows"]}
    old_alert = load(root/"data/audit20/alert.json")
    require(len(lookup) in (192, 208) and len(old["rows"]) == len(old_alert["rows"]) == 200, "panel size")
    for r in old["rows"]:
        if r["arm"] != "high" or len(lookup) == 208:
            v = lookup[r["seed"], r["arm"]]
            require(v["y"][:3] == [r["final"][k] for k in TARGETS[:3]], "previous endpoint")
    for r in old_alert["rows"]:
        key = (r["seed"], r["wave"].split("-", 1)[1])
        if key[1] != "high" or len(lookup) == 208:
            i = doc["columns"]["support"].index("log_swap_ratio")
            require(abs(np.exp(lookup[key]["x"]["384"]["support"][i])-r["ratio"]) < 1e-8, "old alert")
    arms = sorted({r["arm"] for r in doc["rows"]} - {"high"})
    expected = load(root/"data/behavior/design.json")["discovery_arms"]
    require(arms == sorted(set(expected)-{"high"}) and len(lookup) == len(doc["rows"]), "duplicate or missing policy")
    report = dict(schema="rf.longitudinal20.report.v1", panel=digest(raw), arms=arms, targets=TARGETS)
    cols = doc["columns"]
    x, y = matrices(doc, arms)
    report["opportunity"] = alerts(x, y, cols, arms)
    report["exposure"] = exposure(x, cols)
    for split in ("c01_to_c02", "loso"):
        result = report[split] = {}
        for key in ("128", "384", "128+384"):
            summary, pred = evaluate(x, y, key.split("+"), arms, cols, split)
            if key == "384":
                summary["predictions_pct"] = {k: 100*pred[k] for k in ("motion", "body", "physics")}
                test_ids = [SEEDS.index(s) for s in summary["seeds"]]
                summary["worst_exchange_per_seed"] = {
                    k: classification(v[..., 2] == v[..., 2].max(1, keepdims=True), y[test_ids], summary["seeds"])
                    for k, v in pred.items() if k in ("motion", "body", "physics")}
            result[key] = summary
    if len(doc["rows"]) == 208:
        full = sorted(arms + ["high"])
        xf, yf = matrices(doc, full)
        report["with_high"] = {k: evaluate(xf, yf, ["384"], full, cols, k)[0] for k in ("c01_to_c02", "loso")}
        idx = cols["state"].index("swap_candidate")
        cut = report["opportunity"]["alerts"]["swap_candidate_q10"]["cut"]
        flags = xf["384"]["state"][..., idx] <= cut
        report["with_high"]["same_cut"] = dict(c01=classification(flags[:8], yf[:8], SEEDS[:8]),
                                               c02=classification(flags[8:], yf[8:], SEEDS[8:]))
    result = normalize(report)
    path = folder/"report.json"
    if check:
        expected = load(path)

        def equal(a, b):
            if isinstance(a, dict):
                return isinstance(b, dict) and set(a) == set(b) and all(equal(v, b[k]) for k, v in a.items())
            if isinstance(a, list):
                return isinstance(b, list) and len(a) == len(b) and all(equal(v, w) for v, w in zip(a, b))
            if isinstance(a, float):
                return isinstance(b, (int, float)) and abs(a-b) <= 2e-7
            return a == b
        require(equal(result, expected), "report drift")
    else:
        path.write_text(json.dumps(result, sort_keys=True, allow_nan=False)+"\n", encoding="utf-8", newline="\n")
    print("rows", len(doc["rows"]), "targets", TARGETS)
    for k in ("c01_to_c02", "loso"):
        print(k, "384", result[k]["384"]["mae"])


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--extract", type=Path, metavar="BEHAVE18")
    args.add_argument("--shared", action="store_true", help="only 12 methods from the Dec 20 audit")
    args.add_argument("--data", type=Path, default=Path("data/longitudinal20"))
    args.add_argument("--check", action="store_true")
    opt = args.parse_args()
    if opt.extract:
        print(json.dumps(extract(opt.extract, opt.shared), sort_keys=True, separators=(",", ":"), allow_nan=False))
    else:
        analyze(opt.data, opt.check)


if __name__ == "__main__":
    main()
