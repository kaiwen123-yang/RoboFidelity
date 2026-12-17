"""Offline checks for the 8013 straight restart crossover. No GPU or SSH."""
import argparse
import csv
from datetime import datetime
import hashlib
import io
import itertools
import json
import math
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data/restart_cross"
HISTORY = ROOT / "data/v3_long/control"
PLAN = json.loads((HISTORY / "restart_diagnostic.json").read_bytes())["proposed_only"]
JOBS = {x["train"]:x for x in PLAN["jobs"]}
LEVELS = ("stock", "fixed")
CELLS = list(itertools.product(LEVELS, repeat=2))
GROUPS = ("stop_short", "stop_long", "load", "bias", "unseen_combo")
FLAGS = ("full", "before", "dense_settled", "speed", "progress", "position_ok")
DRIVER = ROOT / "tools/restart_eval.py"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate(x, train, solver, repeat):
    assert (x["train"], x["solver"], x["repeat"]) == (train, solver, repeat)
    assert x["id"] == f"{train}-{solver}-{repeat}"
    assert x["checkpoint"] == JOBS[train]["checkpoint_sha256"] and x["actor"] == JOBS[train]["actor_hash"]
    assert x["seed"] == PLAN["seed"] == 8013 and x["panel"] == PLAN["panel"] == "straight"
    assert x["matrix"] == PLAN["matrix_sha256"] and x["steps"] == 384 * 600 * 100 and x["updates"] == 0
    assert x["info"]["xml"] == json.loads((ROOT / "experiments/terrain_memory/p02x/rigid.json").read_bytes())["xml_sha256"]
    assert x["info"]["driver_sha256"] == sha(DRIVER)
    assert x["info"]["mjwarp"] == x["info"]["mujoco"] == "4.0.0"
    assert x["all384"] == dict(n=384, completed=384, failed=0, fall=0, joint_limit=0, nonfinite=0, warnings=0)
    assert x["obs_verified"] == 384 * 600 and x["target_max_rad"] < 3.e-5
    assert x["elapsed_s"] > x["loop_s"] > 0
    assert datetime.fromisoformat(x["ended"]) > datetime.fromisoformat(x["started"])
    assert set(x["trace_sha256"]) == {"qpos", "qvel", "fz", "normalized_actor"}
    assert all(len(bytes.fromhex(v)) == 32 for v in [*x["trace_sha256"].values(), x["first_action"]])
    c, s = x["cases"], x["stops"]
    assert s["n"] == s["full"] == 320 and c["world"] == list(range(64, 384))
    assert all(len(vals) == 320 for vals in c.values())
    assert all(v == 600 for v in c["first"]) and not any(c["reason"])
    assert all(type(n) is int and n >= 0 for n in c["post_switch_count"])
    switch = [n > 0 for n in c["post_switch_count"]]
    valid = [all(c[k][i] for k in FLAGS) for i in range(320)]
    strict = [a and b for a,b in zip(valid, switch)]
    assert strict == c["exchange_joint"]
    assert sum(valid) == s["directed_dense_joint"] and sum(switch) == s["post_switch"]
    for k in (*FLAGS, "exchange_joint"):
        assert all(type(v) is bool for v in c[k]) and sum(c[k]) == s[k]
    for field, label in [("post_position_m", "post_m"), ("post_work_J", "post_J")]:
        assert all(math.isfinite(v) for v in c[field])
        assert math.isclose(median(c[field]), s[label][1], abs_tol=1.e-9)
    for i, group in enumerate(GROUPS):
        for j, side in enumerate(("left", "right")):
            begin = 64*i + 32*j
            sub = x["by_group"][group + "_" + side]
            assert sub["n"] == 32 and sub["exchange_joint"] == sum(strict[begin:begin+32])
    return x


def contrast(left, right):
    a, b = left["cases"]["exchange_joint"], right["cases"]["exchange_joint"]
    lost = [i+64 for i, (before, after) in enumerate(zip(a,b)) if before and not after]
    gained = [i+64 for i, (before, after) in enumerate(zip(a,b)) if after and not before]
    assert len(a) == len(b) == 320 and len(gained) - len(lost) == sum(b) - sum(a)
    return dict(left=left["id"], right=right["id"], net=sum(b)-sum(a), flipped=len(lost)+len(gained),
                lost=lost, gained=gained)


def critical_cases(by_cell):
    # Collapse technical repetitions by world. No inference about training-seed variability.
    rows = {t:[r["cases"] for s in LEVELS for r in by_cell[t,s]] for t in LEVELS}
    old, new = rows.values()
    keep = [i for i in range(320) if all(r["exchange_joint"][i] for r in old)
            and not any(r["exchange_joint"][i] for r in new)]
    rescued = [i for i in range(320) if not any(r["exchange_joint"][i] for r in old)
               and all(r["exchange_joint"][i] for r in new)]
    out = dict(always_lost=[i+64 for i in keep], always_gained=[i+64 for i in rescued],
               by_group={g:sum(i//64 == j for i in keep) for j,g in enumerate(GROUPS)})
    # The same direction and draw ID recur across conditions. Report that overlap explicitly.
    sets = [{i % 64 for i in keep if i // 64 == j} for j in (1,2,3)]
    out["long_load_bias_common_slots"] = sorted(set.intersection(*sets))
    out["long_load_bias_union_slots"] = sorted(set.union(*sets))
    out["by_direction"] = dict(left=sum(i % 64 < 32 for i in keep),
                               right=sum(i % 64 >= 32 for i in keep))
    for train, cases in rows.items():
        out[train] = dict(no_speed_and_no_switch_in_all_six=sum(
            all(not r["speed"][i] and r["post_switch_count"][i] == 0 for r in cases) for i in keep))
        for k in ("post_position_m","post_switch_count","post_work_J"):
            out[train][k] = median(median(r[k][i] for r in cases) for i in keep) if keep else None
    return out


def analyze():
    assert sha(BASE / "evaluation-repair.json") == "6f54073a651520e90e6a49d1e44e4cccdd36471e4edf911f78abf9ff85d96894"
    series, files, table, summaries = {}, {}, [], {}
    for a,b in CELLS:
        group = []
        for rep in range(1,4):
            path = BASE / "records" / f"{a}-{b}-{rep}.json"
            files[path.name] = sha(path)
            x = validate(json.loads(path.read_bytes()),a,b,rep)
            group.append(x)
            s, c = x["stops"], x["cases"]
            row = dict(id=x["id"], train=a, evaluate=b, repeat=rep, n=320, all_falls=x["all384"]["fall"],
                       passed=s["exchange_joint"], settled=s["dense_settled"], speed=s["speed"],
                       switch=s["post_switch"], position=s["position_ok"], progress=s["progress"],
                       median_post_cm=100*median(c["post_position_m"]), median_post_J=median(c["post_work_J"]),
                       loop_s=x["loop_s"], elapsed_s=x["elapsed_s"])
            for i,g in enumerate(GROUPS):
                row[g] = sum(c["exchange_joint"][64*i:64*i+64])
            table.append(row)
        series[a,b] = group
        passed = [x["stops"]["exchange_joint"] for x in group]
        summaries[a+"-"+b] = dict(passed=passed, percent=100*mean(passed)/320,
                                   trace_variants={k:len({r["trace_sha256"][k] for r in group})
                                                   for k in group[0]["trace_sha256"]},
                                   repeat_flips=[contrast(x,y)["flipped"] for x,y in itertools.combinations(group,2)])
    assert {p.name for p in (BASE/"records").glob("*.json")} == set(files)
    all_rows = [r for group in series.values() for r in group]
    assert all(r["info"] == all_rows[0]["info"] for r in all_rows)
    for train in LEVELS:
        assert len({r["first_action"] for r in all_rows if r["train"] == train}) == 1
    assert len({r["first_action"] for r in all_rows}) == 2
    def comparison(k, i):
        one = series[(k,"stock") if i == 0 else ("stock",k)]
        two = series[(k,"fixed") if i == 0 else ("fixed",k)]
        pairs = [contrast(u,v) for u,v in zip(one,two)]
        return dict(mean_delta_pp=100*mean(x["net"] for x in pairs)/320, pairs=pairs)
    by_eval = {s:comparison(s,1) for s in LEVELS}
    by_train = {t:comparison(t,0) for t in LEVELS}
    interaction = by_eval["fixed"]["mean_delta_pp"]-by_eval["stock"]["mean_delta_pp"]
    assert math.isclose(interaction, by_train["fixed"]["mean_delta_pp"]-by_train["stock"]["mean_delta_pp"], abs_tol=1.e-10)
    summary = dict(info=all_rows[0]["info"], files=files, n_evaluations=len(all_rows), decisions=12*384*600,
                   physical_steps=sum(r["steps"] for r in all_rows),
                   wall_s=sum(r["elapsed_s"] for r in all_rows), loop_s=sum(r["loop_s"] for r in all_rows),
                   cells=summaries, change_weights_same_evaluator=by_eval, change_evaluator_same_weights=by_train,
                   interaction_pp=interaction, stable_subset=critical_cases(series))
    return summary, table


def comparison_tables(summary, table):
    names = {"stock":"原版", "fixed":"定序版"}
    lines = ["# 同一张卡的十二次直行评测", "",
             "[分析结论](../../docs/restart-cross.md) · [计分与复算方法](README.md) · [逐次原始记录](records/) · [配对位置](summary.json)", "",
             "每次新建 384 个仿真世界。其中 320 个位置有停令，64 个不停对照只计入完整执行与跌倒。"
             "同一模型反复测试只反映评测波动。三次的均值不增加独立训练样本。", "",
             "## 四种组合", "",
             "| 模型来自 | 用哪套仿真评测 | 三次严格通过数，各 320 次 | 平均通过率 | 三对复测中判定不同的位置数 | 位置 / 速度 / 足力 / 动作的不同摘要数 |",
             "|---|---|---:|---:|---:|---:|"]
    for a, b in CELLS:
        x = summary["cells"][a+"-"+b]
        hashes = x["trace_variants"]
        lines.append(f"| {names[a]} | {names[b]} | " + "、".join(map(str,x["passed"])) +
                     f" | {x['percent']:.2f}% | " + "、".join(map(str,x["repeat_flips"])) + " | " +
                     " / ".join(str(hashes[k]) for k in ("qpos","qvel","fz","normalized_actor")) + " |")
    lines += ["", "复测配对次序为第 1 与 2 次、第 1 与 3 次、第 2 与 3 次。"
              "摘要数为 1 表示三次记录的该数组完全匹配，为 3 表示三份记录互不相同。", "",
              "## 同一位置前后变化", "",
              "每次只改一项，均从原版换到定序版。下表按相同轮次比较 320 对位置。先后顺序见[执行程序](../../tools/restart_eval.py)。", "",
              "| 变化项 | 保持不变的条件 | 三次由通过变失败 | 三次由失败变通过 | 三次净变化 | 平均变化（百分点） |",
              "|---|---|---:|---:|---:|---:|"]
    for key, item, fixed in [("change_weights_same_evaluator","换模型","评测器"),
                            ("change_evaluator_same_weights","换评测器","模型")]:
        for value in LEVELS:
            stats = summary[key][value]
            pairs = stats["pairs"]
            lines.append(f"| {item} | {names[value]}{fixed} | " +
                         " | ".join("、".join(str(len(r[k])) for r in pairs) for k in ("lost","gained")) +
                         " | " + "、".join(f"{r['net']:+d}" for r in pairs) +
                         f" | {stats['mean_delta_pp']:+.3f} |")
    lines += ["", "## 逐次运动结果", "",
              "停稳、达速、换支和严格通过均为 320 次中的通过次数。位移为放行首秒沿指令方向的实际位移中位数，功为同一秒内关节绝对机械功中位数。", "",
              "| 模型 | 评测器 | 次数 | 停稳 | 达速 | 有序换支 | 严格通过 | 位移（厘米） | 功（焦耳） | 跌倒 / 384 |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in table:
        lines.append(f"| {names[r['train']]} | {names[r['evaluate']]} | {r['repeat']} | {r['settled']} | {r['speed']} | "
                     f"{r['switch']} | {r['passed']} | {r['median_post_cm']:.2f} | {r['median_post_J']:.2f} | {r['all_falls']} |")
    lines += ["", "## 每类工况的三次通过数", "",
              "每个数字的分母是 64，左右镜像各 32。", "",
              "| 模型 | 评测器 | 短停 | 长停 | 额外下压力 | 关节指令偏差 | 复合扰动 |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for a,b in CELLS:
        subset = [r for r in table if (r["train"], r["evaluate"]) == (a,b)]
        lines.append(f"| {names[a]} | {names[b]} | " + " | ".join("、".join(str(r[g]) for r in subset) for g in GROUPS) + " |")
    return ("\n".join(lines)+"\n").encode()


def outputs(summary, table):
    csv_text = io.StringIO()
    writer = csv.DictWriter(csv_text, fieldnames=table[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(table)
    return {"summary.json":(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False)+"\n").encode(),
            "runs.csv":csv_text.getvalue().encode(), "tables.md":comparison_tables(summary,table)}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()
    result, records = analyze()
    for name, b in outputs(result, records).items():
        if args.export:
            (BASE/name).write_bytes(b)
        else:
            assert (BASE/name).read_bytes() == b, name
    print("Verified 12 actual evaluations, zero training updates, four cells and three repeats.")
    for name, x in result["cells"].items():
        print(name, x["passed"], x["repeat_flips"], x["trace_variants"])
    for key in ("change_weights_same_evaluator", "change_evaluator_same_weights"):
        print(key, {k:x["mean_delta_pp"] for k,x in result[key].items()})
    print("Always lost", len(result["stable_subset"]["always_lost"]), "always gained",
          len(result["stable_subset"]["always_gained"]))
