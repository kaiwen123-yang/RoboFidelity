"""Audit the benefit of equal-budget decisions against measured PPO update errors."""
from __future__ import annotations

import argparse
from collections import defaultdict
from itertools import combinations
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import rf_gain_report as gain
from tools import rf_quality_trajectory as quality
from tools.rf_quality_report import bundle, check, check_profile, counts, digest, load

OUTPUT = ROOT / "data/opportunity20/learning.json"
GAIN = ROOT / "data/gain"
QUALITY = ROOT / "data/quality"
SWAPS = ("event", "td", "mean", "physics", "joint")
LISTS = tuple(m for m in gain.ON if m != "shuffled")
SPLITS = tuple(combinations(range(6), 3))


def avg(seq):
    values = list(seq)
    return math.fsum(values) / len(values)


def reduction(base, candidate):
    return [a - b for a, b in zip(base, candidate, strict=True)]


def best(scores):
    # Entry zero denotes staying with rnd0. Positive ties follow archive order.
    return max(range(len(scores) + 1), key=lambda i: scores[i - 1] if i else 0.)


def decision(scores, effects):
    """One isolated exchange or list per window. Never add multiple effects."""
    index = best(scores)
    return (effects[index - 1], 1.) if index else (0., 0.)


def cross_order(deltas):
    """All 20 directed splits, equal weight per split. Return one result per window."""
    selected, active = [], []
    for fit in SPLITS:
        left = [avg(d[j] for j in fit) for d in deltas]
        right = [avg(d[j] for j in range(6) if j not in fit) for d in deltas]
        index = best(left)
        selected.append(right[index - 1] if index else 0.)
        active.append(float(bool(index)))
    return avg(selected), avg(active)


def choices(deltas, forecasts):
    """A uniform proposal, one chosen option, or the best allowable option with hindsight."""
    effects = [avg(d) for d in deltas]
    out = dict(random=(avg(effects), 1.), hindsight=decision(effects, effects),
               three_to_three=cross_order(deltas))
    for name, scores in forecasts.items():
        out[name] = decision(scores, effects)
    return out


def signed_proposal(scores, effects):
    # Draw ONE of 16 uniformly, then accept iff predicted positive.
    return avg(e if s > 0 else 0. for s, e in zip(scores, effects, strict=True)), avg(s > 0 for s in scores)


def summarize(records):
    """Keep paired windows and training seeds, not PPO permutations, as aggregation levels."""
    by_method = {}
    for method in records[0][2]:
        rows = [(tag, options[method][0], options[method][1], options["random"][0])
                for tag, _, options in records]
        worst = min(rows, key=lambda row: row[1])
        seeds = {str(s): avg(v for tag, v, _, _ in rows if tag[0] == s) for s in gain.TEST}
        by_method[method] = dict(
            delta_D=avg(v for _, v, _, _ in rows), by_seed=seeds,
            omit_seed={s: avg(v for k, v in seeds.items() if k != s) for s in seeds},
            positive_windows=sum(v > 0 for _, v, _, _ in rows),
            negative_windows=sum(v < 0 for _, v, _, _ in rows),
            active=avg(p for _, _, p, _ in rows),
            worst=dict(window=worst[0], delta_D=worst[1]))
        # Phase-dependent decisions may correlate with held-out effects, so don't
        # infer the active-matched baseline for cross-validation from pooled means.
        if method != "three_to_three":
            by_method[method]["over_same_rate_random"] = avg(v - p * r for _, v, p, r in rows)
    return dict(windows=len(records), baseline_D=avg(b for _, b, _ in records), rules=by_method)


def inspect_axis(files, closed, axis, original):
    proposal, single, schedules, feedback = [], [], [], []
    nonlinear = []
    for seed, update, panel in gain.tasks("score"):
        name = gain.key(seed, update, panel) + ".json"
        paths = {r["start"]: r for r in closed["closed/" + name]["blocks"] if r["axis"] == axis}
        for data, hold in zip(files["score/" + name]["blocks"], files["hold/" + name]["blocks"], strict=True):
            if data["axis"] != axis:
                continue
            tag = [seed, update, panel, data["start"]]
            base = gain.metric(hold["orders"], "rnd0")
            ref = avg(base)
            ds, pred = [], defaultdict(list)
            for sample in data["swap"]:
                t = str(sample["pair"][0])
                da, db, both = [reduction(base, gain.metric(hold["orders"], t + s)) for s in ("a", "b", "ab")]
                ds.extend([da, db])
                for m in SWAPS:
                    pred[m].extend(sample["marginal"][m])
                if avg(da) > 0 and avg(db) > 0 and avg(both) < 0:
                    nonlinear.append(dict(window=tag, pair=sample["pair"], delta_D=[avg(da), avg(db), avg(both)]))
            check(len(ds) == 16 and all(len(v) == 16 for v in pred.values()), "single swap cohort")
            effects = list(map(avg, ds))
            gated = {m: signed_proposal(v, effects) for m, v in pred.items()}
            gated.update(random=(avg(effects), 1.), hindsight=signed_proposal(effects, effects))
            proposal.append((tag, ref, gated))
            single.append((tag, ref, choices(ds, pred)))

            # Each candidate was produced on a causal prefix. Comparing 32-step
            # totals to choose a candidate is an offline diagnostic.
            estimates = [data["predicted_gain"][m] for m in LISTS]
            for scope in ("frozen", "closed"):
                if scope == "closed":
                    if tag[-1] not in paths:
                        continue
                    arms = paths[tag[-1]]["arms"]
                    costs = {m: [r[0] for r in arms[m]["metrics"]] for m in (*LISTS, "rnd0")}
                else:
                    costs = {m: gain.metric(data["orders"], m) for m in (*LISTS, "rnd0")}
                deltas = [reduction(costs["rnd0"], costs[m]) for m in LISTS]
                options = choices(deltas, {"predicted_total": estimates})
                for m in ("event", "td", "physics", "joint", "additive"):
                    options[m] = (avg(deltas[LISTS.index(m)]), 1.)
                target = schedules if scope == "frozen" else feedback
                target.append((tag, avg(costs["rnd0"]), options))
    check(len(nonlinear) == original["interaction"]["joint_hurt"], "joint reversal")
    paired = {tuple(tag) for tag, _, _ in feedback}
    matched = [row for row in schedules if tuple(row[0]) in paired]
    check(len(feedback) == len(matched) == 60, "closed-loop window pairing")
    return dict(signed_proposal=summarize(proposal), best_single=summarize(single),
                matched_frozen_lists=summarize(matched),
                frozen_lists=summarize(schedules), closed_lists=summarize(feedback),
                joint_reversal=min(nonlinear, key=lambda r: r["delta_D"][2]))


def continuation(folder, late):
    steps = 64 if late else 32
    prior = load(QUALITY / ("late-summary.json" if late else "interventions.json"))
    train = quality.verify(folder, late)
    result = {}
    with bundle(folder, "measures") as z:
        for axis in ("L", "N"):
            observations, records = [], []
            for s in gain.TEST:
                for u in ((448,) if late else (128, 448)):
                    case = gain.key(s, u, 3 if late else 2)
                    raw = json.loads(z.read("rank/" + case + ".json"))
                    origin = json.loads(z.read("targets/" + case + ".json"))["receipt"]
                    first = next(v["metrics"] for v in raw["results"] if v["start"] == 224 and v["axis"] == axis)
                    damage, passed, falls = {}, {}, {}
                    for m in quality.DECISIONS:
                        r = train[s, u, axis, m]
                        check(r["origin"] == origin and first[m]["mask"][:4] == r["training"][0]["mask"][:4],
                              "initial pairing")
                        check_profile(m, counts(first[m]["mask"]))
                        check(len(first[m]["orders"]) == len(raw["orders"]) == 4, "quality orders")
                        damage[m] = avg(row[0] for row in first[m]["orders"])
                        panel = r["panels"][str(steps)]
                        passed[m], falls[m] = panel["success"], panel["fall"]
                        check(passed[m] == prior["results"][axis]["methods"][m]["by_start"][f"{s}-{u}"],
                              "endpoint score")
                    observations.append((s, damage, passed))
                    pick = min(quality.DECISIONS, key=damage.get)
                    records.append(dict(seed=s, start=u, pick=pick, D=damage[pick], event_D=damage["event"],
                                        passed=passed[pick], event_passed=passed["event"], falls=falls[pick],
                                        event_falls=falls["event"], best_passed=max(passed.values())))
            paired = quality.concordance(observations)
            check(paired == prior["indicators"][axis]["sampled_D"], "pairwise agreement")
            result[axis] = dict(
                records=records, concordance=paired, strict_n=30 * len(records), fall_n=36 * len(records),
                totals={k: sum(r[k] for r in records)
                        for k in ("passed", "event_passed", "falls", "event_falls", "best_passed")})
    return result


def forecast():
    report = load(QUALITY / "forecast.json")
    check(report["primary"] == "384-512" and len(report["test"]) == 32, "forecast cohort")
    study = report["results"][report["primary"]]["success"]
    out = {}
    for m in ("plan", "pre_all", "measured_d"):
        mae = avg(abs(a - b) for a, b in zip(study["prediction"][m], study["truth"], strict=True))
        check(abs(mae - study["stats"][m]["mae"]) < 1e-10, "forecast MAE")
        out[m] = mae
    return out


def sources():
    files = [Path(__file__).resolve(), Path(gain.__file__), Path(quality.__file__),
             Path(quality.report.__file__), GAIN / "summary.json", QUALITY / "interventions.json",
             QUALITY / "late-summary.json", QUALITY / "forecast.json"]
    for base, names in ((GAIN, ("gain-evaluation", "gain-closed")), (QUALITY, ("measures", "training", "late"))):
        files.extend(base / "bundles" / (name + ".json") for name in names)
    return {p.relative_to(ROOT).as_posix(): digest(p) for p in files}


def replay(folder_gain, folder_quality):
    files = gain.read_bundle(folder_gain, "evaluation")
    closed = gain.read_bundle(folder_gain, "closed")
    original = load(GAIN / "summary.json")
    verified = json.loads(json.dumps(gain.summarize(files, closed)))
    check(quality.report.equal(verified, original), "previous exchange and roster report")
    output = dict(
        schema="rf.learning.audit.1", sources=sources(), seeds=gain.TEST, orders=original["orders"],
        candidates=LISTS, quality_candidates=quality.DECISIONS,
        notes=[
            "探索性复算。每窗口16世界、32拍，每拍4席。L改积分步长，N改求解容差。N的迭代量未固定。",
            "D是32次Adam后参数增量相对同序参照的平方误差，分母为参照增量的平方范数。delta_D为rnd0的D减候选D，正值表示更接近参照。",
            "signed_proposal每窗口均匀抽一次实测换位，预测为正才换。换位包含同时撤掉一人的名额与给另一人精算，不能归因于单个世界。best_single回看16个备选，选最高正分，平分取归档首项。不累加单独换位。",
            "random是均匀抽候选的精确期望。active为采用率。over_same_rate_random扣除同窗口同采用率随机选择的期望。另保留最差窗口，编号依次为种子、轮次、面板、起拍。",
            "three_to_three用三个真实PPO顺序挑最大正改善，在另三个计分。遍历20种有向划分并先在每窗口内平均。hindsight用六序挑选并在同六序记分。两者均需事后信息。",
            "frozen_lists与closed_lists按各自轨迹和随机首份名单rnd0配对。predicted_total用冻结轨迹上整窗联合总分选择13种规则之一或回退，即便在闭环中也只是离线诊断。",
            "matched_frozen_lists只取与60个短闭环相同的起点。两类数据均覆盖同一批四个留出种子。重新生成轨迹会改变更新与误差参照。",
            "32和64轮续训另有四种顺序。对每个起点选首个冻结窗口D最低的九法之一，读取该法实际续训通过与跌倒数，和事件对照。首拍相同起点，不要求以后名单相同。reserve只固定每窗口总席数。best_passed是事后最多通过数。",
            "脚本用 check 核对已跟踪摘要和预测。完整 replay 需要 gain-evaluation.zip、gain-closed.zip、measures.zip、training.zip、late.zip，分别通过 --gain 和 --quality 指定两个目录。",
            "384到512项在另一批32份策略上复算成功率预测平均绝对误差，单位为百分点。窗口、顺序和场景均非新增独立种子，未证明同质量节时。"
        ],
        gain={a: inspect_axis(files, closed, a, original["axes"][a]) for a in ("L", "N")},
        continuation={str(steps): continuation(folder_quality, steps == 64) for steps in (32, 64)},
        forecast_mae_pp=forecast())
    return json.loads(json.dumps(output, allow_nan=False), parse_float=lambda x: round(float(x), 13))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("check", "replay", "build"))
    cli.add_argument("--gain", type=Path, default=ROOT / "local/rf-gain-20261218")
    cli.add_argument("--quality", type=Path, default=ROOT / "local/rf-quality-20261218")
    args = cli.parse_args()
    if args.mode == "check":
        r = load(OUTPUT)
        check(sources() == r["sources"] and all(abs(r["forecast_mae_pp"][k] - v) < 1e-10
                                              for k, v in forecast().items()), "source or forecast drift")
        print("Checked tracked sources and forecast only. Use replay with the five archives for full verification.")
        return
    r = replay(args.gain, args.quality)
    if args.mode == "build":
        with OUTPUT.open("w", encoding="utf8", newline="\n") as stream:
            json.dump(r, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
    else:
        check(r == load(OUTPUT), "gain audit drift")
    for axis, result in r["gain"].items():
        print(axis, {k: v["delta_D"] for k, v in result["best_single"]["rules"].items()})


if __name__ == "__main__":
    main()
