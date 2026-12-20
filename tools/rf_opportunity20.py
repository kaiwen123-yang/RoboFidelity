"""Replay private Go2 first-action budgets on the archived c02 step-size forks."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import rf_speed_budget as budget
from tools.rf_speed_budget import check, read, sha

HERE = ROOT / "data/opportunity20"
CLOCK = ROOT / "data/clock20"
OLD = ROOT / "data/speed20/budget"
SHAPE = (13, 8, 20, 16)
KEYS = ("L128", "L384")
FIELDS = ("gain", "late", "score", "tiers")


def extract(base, path):
    """Requires the original archives, outside the repository. No training or fitting."""
    check(os.environ.get("CODEX_HOOK") == "0" and
          os.environ.get("CUDA_VISIBLE_DEVICES") == "-1", "CPU extraction only")
    cfg = base.parent / "speed20/budget"
    budget.verify(cfg)
    original = read(cfg / "report.json")
    check(sha(base / "design.json") == budget.DESIGN and
          sha(base / "models/local.json") == original["sources"]["model"], "frozen design")
    heads = read(cfg / "heads.json")["heads"]
    arrays, sources = {}, {}
    for key in KEYS:
        table = budget.panel(base, "c02", int(key[1:]), sources)["L"]
        cost = table["cost"].mean(-1)
        tail = table["tail"]
        score = budget.infer(table["x"], heads[key]["whole"])[..., 0]
        tiers = table["tiers"]
        check(np.isin(tiers, [0, 1, 2, 3]).all(), "event classes")
        values = cost[..., 0] - cost[..., 1], tail[..., 0] - tail[..., 1], score, tiers.astype("u1")
        for name, value in zip(FIELDS, values):
            arrays[key + "_" + name] = value.reshape(SHAPE)
    check(len(sources) == 26 and all(original["sources"][k] == v for k, v in sources.items()),
          "probe archive or receipt changed")
    with path.open("xb") as stream:
        np.savez_compressed(stream, **arrays)
    print("26 verified probe archives", sha(path))


def ranks(values):
    return np.argsort(np.argsort(-values, axis=-1, kind="stable"), axis=-1)


def tick_choices(values, shared=False):
    # A retrospective sort. A score may be available now even when its rank in time is not.
    x = values.mean(-1)
    if shared:
        x = x.mean(1, keepdims=True)
    return np.broadcast_to((ranks(x) < 5)[..., None], values.shape)


def online_ticks(counts, phase):
    """One high tick per 16 votes, capped and filled to exactly five out of twenty."""
    check(counts.shape[-1] == 20 and 0 <= phase < 16 and
          np.isin(counts, np.arange(17)).all(), "online vote panel")
    credit = np.full(counts.shape[:-1], phase, dtype=int)
    remaining = np.full_like(credit, 5)
    mask = np.zeros_like(counts, dtype=bool)
    for t in range(20):
        credit += counts[..., t]
        chosen = (remaining > 0) & ((credit >= 16) | (remaining == 20 - t))
        mask[..., t] = chosen
        credit -= 16 * chosen
        remaining -= chosen
    check((remaining == 0).all(), "unspent whole ticks")
    return mask


def public_table(curve, ticks):
    """Minimize mean path over uniformly rotated public lists, indexed by splits and seats.

    At any t, each list entry has probability 1/ticks. Linearity gives the mean
    of the fixed-k curve over the list. This is NOT a general bound on adaptive schedules.
    """
    width = len(curve) - 1
    size = (ticks + 1, ticks * width + 1)
    best = np.full(size, np.inf)
    best[0, 0] = 0
    parents = []
    for _ in range(ticks):
        nxt, last = np.full(size, np.inf), np.full(size, -1, dtype=int)
        for k, loss in enumerate(curve):
            s = int(0 < k < width)
            prev = best[:size[0] - s, :size[1] - k]
            improves = prev + loss < nxt[s:, k:] - 1e-13
            nxt[s:, k:][improves] = (prev + loss)[improves]
            last[s:, k:][improves] = k
        best = nxt
        parents.append(last)

    def recover(s, n):
        counts = []
        for last in reversed(parents):
            k = int(last[s, n])
            check(k >= 0, "infeasible public list")
            counts.append(k)
            n -= k
            s -= int(0 < k < width)
        check(s == n == 0, "remaining workload")
        return sorted(counts)
    return best / ticks, recover


def frontier(curve, targets):
    best, recover = public_table(curve, 20)

    def point(s, n):
        k = recover(s, n)
        check(abs(sum(curve[j] for j in k) / 20 - best[s, n]) < 1e-11, "DP reconstruction")
        return dict(path=float(best[s, n]), high=int(n), steps_per_policy=50 * (320 + int(n)),
                    executions=13 * (20 + int(s)), k=k)

    by_splits = [point(s, 80) for s in range(21) if np.isfinite(best[s, 80])]
    minima = {}
    for label, target in targets.items():
        possible = np.argwhere(best.T <= target + 1e-12)
        # Lexicographic: least integrations, then fewest mixed groups.
        n, s = possible[0]
        minima[label] = point(s, n)
    return dict(fixed_k=curve, at_80=by_splits, minimum_work=minima)


def evaluate(key, probe, arrays, old, head):
    gain, late, score, tiers = [arrays[key + "_" + name] for name in FIELDS]
    for x in (gain, late, score, tiers):
        check(x.shape == SHAPE and np.isfinite(x).all(), "probe values")
    check(np.isin(tiers, [0, 1, 2, 3]).all(), "event classes")
    lo, hi = np.moveaxis(np.asarray(probe["path"]), -1, 0)
    tl, th = np.moveaxis(np.asarray(probe["tail"]), -1, 0)
    for a, b in ((gain.mean(-1), lo - hi), (late.mean(-1), tl - th),
                 (score.mean(-1), probe["predicted_gain"])):
        np.testing.assert_allclose(a, b, atol=1e-12, rtol=0)
    votes = budget.threshold(score, head["selected"], head["thresholds"]["learn"])
    check(np.array_equal((tiers > 0).sum(-1), probe["events"]) and
          np.array_equal((votes | (tiers > 0)).sum(-1), probe["k16"]), "counts")
    uniform = lo - .25 * gain.mean(-1)
    rank = ranks(score)
    perfect = ranks(gain)

    def measure(mask, executions=None):
        # Probabilities are used only for exact expectations of fixed-quota draws.
        check(mask.shape == SHAPE and (mask >= 0).all() and (mask <= 1).all()
              and np.allclose(mask.sum((2, 3)), 80, rtol=0, atol=1e-10), "private quota")
        if executions is None:
            loads = mask.sum((1, 3))
            executions = int(loads.size + ((loads > 0) & (loads < 128)).sum())
        chosen = mask * gain
        actual = lo - chosen.mean(-1)
        diff = (actual - uniform).mean(-1)
        gap = diff.mean(0)
        a, i = np.unravel_index(diff.argmax(), diff.shape)
        return dict(path=float(actual.mean()), tail=float((tl - (mask * late).mean(-1)).mean()),
                    positive=float(chosen.clip(0).mean()), harm=float((-chosen).clip(0).mean()),
                    event_recall=float(mask[tiers > 0].mean()), executions=executions,
                    seed_gap=gap.tolist(), better_seeds=int((gap < -1e-12).sum()),
                    worse_policies=int((diff > 1e-12).sum()),
                    worst=dict(arm=budget.ARMS[a], seed=budget.SEEDS["c02"][i], gap=float(diff[a, i])))

    methods = dict(world_uniform=measure(np.full(SHAPE, .25), 520),
                   world_event=measure(budget.event_expected(tiers, 4), 520),
                   world_score=measure(rank < 4), world_oracle=measure(perfect < 4),
                   shared_uniform=measure(np.full(SHAPE, .25), 260))
    for label, values in (("score", score), ("oracle", gain)):
        methods["policy_" + label] = measure(tick_choices(values))
        methods["batch_" + label] = measure(tick_choices(values, shared=True))
        chosen = ranks(values.reshape(13, 8, 320)) < 80
        methods["flex_" + label] = measure(chosen.reshape(SHAPE))
    methods["policy_events"] = measure(tick_choices((tiers > 0).astype(float)))

    # Integrate all 16 common phases. Executions must be counted before taking expectations.
    online = np.stack([online_ticks(np.asarray(probe["k16"]), p) for p in range(16)])
    mixed = online.any(2) != online.all(2)
    groups = 260 + mixed.sum((1, 2))
    per_phase = (lo - online * gain.mean(-1)).mean((1, 2, 3))
    methods["policy_online"] = measure(np.broadcast_to(online.mean(0)[..., None], SHAPE),
                                      float(groups.mean()))
    check(abs(per_phase.mean() - methods["policy_online"]["path"]) < 1e-12, "online phases")

    # A public parity bit chooses one of two calendars. Never read a partner's score.
    alternate = []
    for phase in (0, 1):
        m = (rank < 8) & ((np.arange(20) % 2 == phase)[:, None])
        alternate.append(measure(m))
    methods["half_split"] = measure((rank < 8) * .5, 390)
    for field in ("path", "tail", "executions"):
        check(abs(methods["half_split"][field] - np.mean([v[field] for v in alternate])) < 1e-12,
              "phase expectation")
    for now, before in (("world_uniform", "uniform25"), ("world_event", "event25"),
                        ("world_score", "fixed_learn")):
        for field in ("path", "tail", "harm", "event_recall", "seed_gap"):
            np.testing.assert_allclose(methods[now][field], old["summary"][before][field],
                                       atol=1e-12, rtol=0)
    check(methods["flex_oracle"]["path"] >= old["frontier"]["oracle"][16][1] - 1e-12
          and all(row["path"] >= methods["flex_oracle"]["path"] - 1e-12
                  for row in methods.values()), "oracle relaxation")
    targets = dict(uniform25=float(uniform.mean()), full_high=float(hi.mean()))
    curves = {}
    for label, pick in (("score", lambda k: rank < k),
                        ("event", lambda k: budget.event_expected(tiers, k)),
                        ("oracle", lambda k: perfect < k)):
        curve = [float(lo.mean() - (gain * pick(k)).mean()) for k in range(17)]
        if label != "oracle":
            j = 3 if label == "score" else 2
            np.testing.assert_allclose(curve, [r[j] for r in old["frontier"]["fixed"]],
                                       atol=1e-12, rtol=0)
        curves[label] = frontier(curve, targets)
    index = np.unravel_index(gain.argmin(), SHAPE)
    a, i, t, w = map(int, index)
    return dict(all_low=float(lo.mean()), targets=targets, methods=methods, half_phases=alternate,
                online_phases=dict(executions=groups.tolist(), path=per_phase.tolist()),
                high_worse=int((gain < 0).sum()), worst_upgrade=dict(
                    arm=budget.ARMS[a], seed=budget.SEEDS["c02"][i], tick=budget.INDICES[t],
                    world=w, gain=float(gain[index]), late=float(late[index])),
                public_lists=curves)


def replay():
    source = HERE / "input.npz"
    data = read(CLOCK / "input.json")
    receipt = read(CLOCK / "report.json")
    old = read(OLD / "report.json")
    heads = read(OLD / "heads.json")["heads"]
    check(sha(CLOCK / "input.json") == receipt["input"] and
          data["arms"] == list(budget.ARMS) and data["seeds"] == budget.SEEDS["c02"] and
          data["indices"] == budget.INDICES and len(data["sources"]) == 26 and
          all(old["sources"][k] == v for k, v in data["sources"].items()) and
          all(sha(OLD / k) == v for k, v in data["budget"].items()) and
          old["program"] == sha(budget.__file__), "source binding")
    with np.load(source, allow_pickle=False) as arrays:
        check(set(arrays.files) == {k + "_" + f for k in KEYS for f in FIELDS}, "input fields")
        rows = {k: evaluate(k, data["probes"][k], arrays, old["results"][k], heads[k]) for k in KEYS}
    files = (source, Path(__file__).resolve(), CLOCK / "input.json", CLOCK / "report.json",
             OLD / "report.json", OLD / "heads.json", Path(budget.__file__))
    return dict(schema="rf.opportunity20.1", sources={p.relative_to(ROOT).as_posix(): sha(p) for p in files},
                shape=list(SHAPE), high_per_policy=80, steps_per_policy=20000, all_high_steps=32000,
                results=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    ep = sub.add_parser("extract")
    ep.add_argument("behave18", type=Path)
    ep.add_argument("output", type=Path)
    sub.add_parser("check")
    sub.add_parser("build")
    args = parser.parse_args()
    if args.command == "extract":
        return extract(args.behave18, args.output)
    report = HERE / "report.json"
    result = replay()
    # Round only the presentation, keeping all intermediate computations in float64.
    result = json.loads(json.dumps(result, allow_nan=False), parse_float=lambda x: round(float(x), 11))
    if args.command == "build":
        with report.open("w", encoding="utf-8", newline="\n") as stream:
            json.dump(result, stream, sort_keys=True, separators=(",", ":"), allow_nan=False)
            stream.write("\n")
    else:
        check(result == read(report), "opportunity replay drift")
    for key, row in result["results"].items():
        print(key, {k: [r["path"], r["executions"]] for k, r in row["methods"].items()})


if __name__ == "__main__":
    main()
