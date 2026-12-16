"""Offline re-score of the **stored indicators** in both historical Go2 evaluations.

Only Python's standard library is used. No raw physics replay, no GPU, no network.
--export writes derived tables, otherwise check them byte for byte.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
from statistics import fmean, median

from long_results import ARMS, OUT, PROTOCOL, audit, read

BASE = OUT / "control"
PANELS = ("now", "lag30", "straight")
PAIRS = [(a, p) for a in ARMS for p in PANELS]
NAMES = ("均方速度停稳＋换支", "峰值速度停稳＋换支", "只额外奖励换支", "只约束动作平滑")
TURNS = ("立即反向转弯", "直行 0.6 秒再转", "持续直行")
GROUPS = ("stop_short", "stop_long", "load", "bias", "unseen_combo")
AWARDS = dict(zip(ARMS, NAMES))
TURN = dict(zip(PANELS, TURNS))
CONDITIONS = dict(zip(GROUPS, ("短停 0.4 秒", "长停 2 秒", "额外下压力", "关节指令偏差", "复合扰动")))
FLAGS = "full before settled dense_settled speed progress position_ok exchange_joint".split()
INTS = FLAGS + "world stop restart first reason post_switch_count".split()
INPUTS = "arm panel world group stop restart".split()
NATIVE = "cb492185223528d1cd6bb95f3f61f1c129f7e9f2"


def read_cases(name):
    meta = read(BASE / (name + ".json"))
    b = (BASE / (name + ".csv")).read_bytes()
    assert audit.sha(b) == meta["csv_sha256"]
    rows = {}
    for x in csv.DictReader(io.StringIO(b.decode())):
        r = {k: v if k in ("arm", "panel", "group") else int(v) if k in INTS else float(v)
             for k, v in x.items()}
        key = (r["arm"], r["panel"], r["world"])
        assert key not in rows
        assert all((math.isfinite(x) if r["full"] else math.isnan(x)) for x in r.values() if isinstance(x, float))
        assert all(r[k] in (0, 1) for k in FLAGS) and r["post_switch_count"] >= -1
        i = r["world"] // 32 - 2
        assert r["group"] == GROUPS[i // 2] + ("_left", "_right")[i % 2]
        assert r["restart"] - r["stop"] == (20, 100, 50, 50, 100)[i // 2]
        rows[key] = r
    assert set(rows) == {(a, p, i) for a, p in PAIRS for i in range(64, 384)}
    return rows, meta["results"]


def check_receipts():
    proof = read(BASE / "receipts.json")
    assert len(proof) == 12
    times = []
    for a,p in PAIRS:
        stage = f"panel-{a}-{p}"
        rec = proof[stage]
        q = rec["receipt"]
        assert rec["exit_code"] == 0 and rec["state"] == "ended" and q["source"] == audit.source
        path = OUT / (stage + ".json")
        result = read(path)
        assert q["id"] == result["id"] == "P04-dev-P8-v3-" + stage
        assert audit.sha(path.read_bytes()) == q["result"] and result["status"] == q["status"] == "scored"
        times.append(result["at"])
    return max(times)


def check_training():
    stages = {"reference": "reference", "A": "long-A", "F": "long-F"}
    checkpoints = {k:{r["arm"]:r for r in read(OUT / (s + ".json"))["records"] if r["seed"] == 8013}
                   for k, s in stages.items()}
    hist = read(BASE / "historical-starts.json")
    windows = read(BASE / "historical-training.json")["windows"]
    assert len(windows) == 32
    train = []
    for a in ARMS:
        h = hist[a]
        x = checkpoints["reference"][a]
        for k, s in stages.items():
            assert read(OUT / (s + ".audit.json"))["starts"][a + "-8013"] == h["initial_state_sha256"]
            assert checkpoints[k][a]["actor_hash"] == x["actor_hash"] != h["actor_hash"]
            assert checkpoints[k][a]["state"] == x["state"]
        assert x["state"]["initial"] == h["initial_sha256"] and x["state"]["schedule"] == h["schedule_sha256"]
        assert x["steps"] == h["optimizer_steps"] == 16384 and x["physics"] == h["physics_steps"] == 838860800
        signature = [h["initial_sha256"], h["schedule_sha256"], x["steps"], x["physics"]]
        assert audit.sha(json.dumps(signature).encode()) == h["signature"]
        blocks = [z for z in windows if z["arm"] == a]
        assert [int(z["last"]) for z in blocks] == list(range(64, 513, 64))
        assert all(z["signature"] == h["signature"] and z["actor_hash"] == h["actor_hash"] for z in blocks)
        assert sum(int(z["falls"]) for z in blocks) == h["falls"]
        log = [json.loads(b) for b in (OUT / (a + ".jsonl")).read_bytes().splitlines()]
        assert len(log) == 512 and audit.loghash(log) == x["state"]["log"]
        train.append(dict(arm=a, first_grad_norm_old=h["first"]["grad_norm"], first_grad_norm_new=log[0]["grad_norm"],
                          first_speed_mae_old=h["first"]["speed_mae"], first_speed_mae_new=log[0]["speed_mae"],
                          last32_speed_mae_old=h["last32_mae"], last32_speed_mae_new=fmean(z["speed_mae"] for z in log[-32:]),
                          falls_old=h["falls"], falls_new=log[-1]["totals"]["falls"]))
    return checkpoints, hist, train


def score(row):
    # Rebuild the last conjunction, including independent displacement and speed tests.
    assert 0 <= row["first"] <= 600
    assert (row["first"] == 600) == bool(row["full"]) == (row["reason"] == 0)
    if not row["full"]:
        assert row["reason"] == 1 and not any(row[k] for k in FLAGS)
        return False, False, False
    assert row["post_switch_count"] >= 0
    assert row["before"] == (row["pre_m"] >= .5 * row["pre_target_m"])
    assert row["progress"] == (row["post_m"] >= .5 * row["post_target_m"])
    dense = all(row[k] for k in ("full", "before", "dense_settled", "speed", "progress"))
    directed = dense and bool(row["position_ok"])
    strict = directed and row["post_switch_count"] > 0
    assert strict == row["exchange_joint"]
    return dense, directed, strict


def indicators(rows):
    scores = [score(r) for r in rows]
    out = {k:sum(r[k] for r in rows) for k in FLAGS}
    fallen = [r for r in rows if r["reason"] & 1]
    out.update(n=len(rows), fall=len(fallen),
               fall_pre=sum(r["first"] < r["stop"] for r in fallen),
               fall_wait=sum(r["stop"] <= r["first"] < r["restart"] for r in fallen),
               fall_early=sum(r["restart"] <= r["first"] < r["restart"]+75 for r in fallen),
               fall_late=sum(r["first"] >= r["restart"]+75 for r in fallen),
               valid_post=sum(r["post_switch_count"] >= 0 for r in rows),
               dense_joint=sum(x[0] for x in scores),
               directed_dense_joint=sum(x[1] for x in scores),
               post_switch=sum(r["post_switch_count"] > 0 for r in rows))
    return out


def validate(rows, result):
    all_cases = result["all384"]
    falls = all_cases["fall"]
    assert all_cases == dict(n=384, completed=384-falls, failed=falls, fall=falls, joint_limit=0, nonfinite=0, warnings=0)
    s = result["stops"]
    assert 0 <= falls - s["fall"] <= 64
    for k, v in indicators(rows).items():
        assert v == s[k], (k, v, s[k])
    for k, field in [("post_m", "post_position_m"), ("post_J", "post_work_J")]:
        values = [r[field] for r in rows if r["full"]]
        if values:
            assert math.isclose(median(values), s[k][1], abs_tol=1e-10)
        else:
            assert s[k] is None


def paired(old, new):
    assert len(old) == len(new) > 0
    for x, y in zip(old, new):
        assert all(x[k] == y[k] for k in INPUTS)
        if x["full"] and y["full"]:
            assert all(x[k] == y[k] for k in ("pre_target_m", "post_target_m"))
    table = {(a, b):0 for a in (0, 1) for b in (0, 1)}
    for x, y in zip(old, new):
        table[x["exchange_joint"], y["exchange_joint"]] += 1
    result = dict(n=len(old), both_pass=table[1, 1], lost=table[1, 0], gained=table[0, 1],
                  both_fail=table[0, 0], delta_pp=round(100 * (table[0, 1] - table[1, 0])/len(old), 6))
    for label, block in (("old", old), ("new", new)):
        metrics = indicators(block)
        del metrics["n"]
        for field in ("track_mae_m_s", "stop_net_m", "post_position_m", "post_work_J", "full_work_J"):
            # Suppress survivor-only means instead of treating censored cases as zeros.
            values = [x[field] for x in block if x["full"]]
            metrics["mean_" + field] = fmean(values) if len(values) == len(block) else None
            metrics["median_" + field] = median(values) if len(values) == len(block) else None
        result.update({label + "_" + k:v for k, v in metrics.items()})
    return result


def study():
    time = check_receipts()
    checks, hist, training = check_training()
    original = (BASE / "historical-panels.csv").read_bytes()
    assert audit.sha(original) == "de8d6915ca00364fb0970b84d921488fb06c4fad6d6047016c8fa497311574cc"
    baseline = {(r["arm"],r["panel"]):r for r in csv.DictReader(io.StringIO(original.decode())) if r["seed"] == "8013"}
    assert set(baseline) == set(PAIRS)
    data, old_meta = read_cases("historical")
    new, new_meta = read_cases("shared")
    panels, subgroups, totals = [], [], []
    for arm, p in PAIRS:
        key = arm + "-" + p
        panel = read(OUT / ("panel-" + key + ".json"))
        assert (panel["arm"], panel["panel"], panel["seed"]) == (arm, p, 8013)
        assert panel["executions"] == 1 and list(panel["scores"]) == ["reference"]
        assert panel["solver"] == "fixed" and panel["protocol"] == audit.sha(PROTOCOL.read_bytes())
        assert panel["bindings"] == {k:dict(actor_source="reference", checkpoint=d[arm]["final_sha"])
                                     for k, d in checks.items()}
        for path, sha in new_meta[key]["members"].items():
            assert panel["files"]["reference/" + path] == sha
        result = panel["scores"]["reference"]
        assert result["strict"] == result["stops"]["exchange_joint"]
        meta = old_meta[key]
        assert meta["source"] == NATIVE and meta["id"] == f"P04-dev-P8-e-{arm}-8013-{p}"
        assert meta["matrix"] == result["matrix"] == new_meta[key]["matrix"]
        for k, value in baseline[arm, p].items():
            if k not in ("arm", "panel", "seed"):
                assert str(meta["matrix"] if k == "matrix" else meta["stops"][k]) == value
        assert meta["training_record"] == hist[arm]["result"]
        for k in ("checkpoint", "signature", "actor_hash", "initial_sha256", "schedule_sha256"):
            assert meta[k] == hist[arm][k]
        old_rows, new_rows = [[d[arm, p, i] for i in range(64, 384)] for d in (data, new)]
        validate(old_rows, meta)
        validate(new_rows, result)
        panels.append(dict(arm=arm, panel=p, old_all_fall=meta["all384"]["fall"],
                           new_all_fall=result["all384"]["fall"], **paired(old_rows, new_rows)))
        for group in GROUPS:
            def subset(rows):
                return [x for x in rows if x["group"].rsplit("_", 1)[0] == group]
            z = paired(subset(old_rows), subset(new_rows))
            assert z["n"] == 64
            subgroups.append(dict(arm=arm, panel=p, condition=group, **z))
    for arm in ARMS:
        totals.append(dict(arm=arm, **paired(*[[d[arm,p,i] for p in PANELS for i in range(64,384)]
                                             for d in (data, new)])))
    return time, training, panels, subgroups, totals


def csv_file(rows):
    f = io.StringIO()
    out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    out.writeheader()
    out.writerows(rows)
    return f.getvalue().encode()


def pair(r, field, scale=1, places=None):
    def fmt(value):
        if value is None:
            return "缺全程数据"
        return str(value) if places is None else f"{value * scale:.{places}f}"
    return " → ".join(fmt(r[k + "_" + field]) for k in ("old", "new"))


def report(training, panels, subgroups, totals):
    lines = ["# 机器狗停走逐项对照", "",
             "[结论与判据](../../../docs/control.md) · [原始来源与复算](README.md)", "",
             "箭头从早期原版指向定序新版，包含训练和评测两处变动。新版独立训练、四份合批和二十四份合批在共同的四份策略上共用右侧评测。每种训练方法只配对一个随机种子。", "",
             "## 成功与失败能否对应到同一次指令", "",
             "逐行按相同的初态、指令、扰动和场景序号配对。每行 320 次停走。正数表示新版多通过，负数表示新版少通过。", "",
             "| 训练奖励 | 起步后 | 严格通过 | 变化（百分点） | 两次都通过 | 成功转失败 | 失败转成功 | 两次都失败 |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    def label(r):
        return f"| {AWARDS[r['arm']]} | {TURN[r['panel']]} |"
    for r in panels:
        lines.append(label(r) + f" {pair(r,'exchange_joint')} | {r['delta_pp']:+.2f} | {r['both_pass']} | {r['lost']} | {r['gained']} | {r['both_fail']} |")
    lines += ["", "## 跌倒和完整执行", "",
              "旧版每项 384 次全程完成，无跌倒。下表列新版，最后四列拆分 320 次停走中的首次跌倒。提前结束即失败，重置后的记录不再计入。", "",
              "| 训练奖励 | 起步后 | 完成 12 秒 / 384 | 跌倒 / 384 | 不停组跌倒 / 64 | 停走跌倒 / 320 | 停令前 | 等待中 | 放行后 1.5 秒内 | 更晚 |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in panels:
        n = r["new_all_fall"]
        lines.append(label(r) + f" {384-n} | {n} | {n-r['new_fall']} | {r['new_fall']} | "
                     f"{r['new_fall_pre']} | {r['new_fall_wait']} | {r['new_fall_early']} | {r['new_fall_late']} |")
    lines += ["", "## 哪一步没做到", "",
              "各项可重叠。移除换支要求后仍需满足停稳、速度、足够前进与完成全程。换支列单独统计起步首秒内的有序对角换支。提前终止的停稳与达速标志计为未通过，不能据此推断跌倒前的动作。", "",
              "| 训练奖励 | 起步后 | 停稳 | 重新达速 | 速度积分够 | 实际位移够 | 不要求换支时通过 | 换支 | 全部通过 |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in panels:
        lines.append(label(r) + " " + " | ".join(pair(r,k) for k in
                     ("dense_settled","speed","progress","position_ok","directed_dense_joint","post_switch","exchange_joint")) + " |")
    lines += ["", "## 实际走了多少，付出多少代价", "",
              "每格取 320 次的算术平均。若有跌倒则不报只对幸存者计算的均值。跟踪误差是全程前向速度绝对误差。停令漂移为停令前后平面净位移，包含制动过程。起步距离为首秒沿目标方向的位移。关节绝对机械功为各关节功率绝对值的时间积分，不能当作电池耗电。", "",
              "| 训练奖励 | 起步后 | 跟踪误差（厘米/秒） | 停令漂移（厘米） | 起步距离（厘米） | 起步首秒功（焦） | 12 秒功（焦） |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for r in panels:
        lines.append(label(r) + " " + " | ".join(pair(r,"mean_" + k, s, 2) for k,s in
                     (("track_mae_m_s",100),("stop_net_m",100),("post_position_m",100),("post_work_J",1),("full_work_J",1))) + " |")
    lines += ["", "## 五类场景各自的通过次数", "",
              "每格 64 次，包括左右各 32 次。下压力和关节指令偏差两类都停 1 秒，复合扰动停 2 秒。", "",
              "| 训练奖励 | 起步后 | " + " | ".join(CONDITIONS.values()) + " |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for r in panels:
        lines.append(label(r) + " " + " | ".join(pair(x, "exchange_joint") for x in subgroups
                     if x["arm"] == r["arm"] and x["panel"] == r["panel"]) + " |")
    lines += ["", "## 与训练日志交叉核对", "",
              "以下跌倒发生在训练探索期间。每种处理的评测另算。第一轮的梯度范数是一个标量，无法据此判断完整梯度夹角。", "",
              "| 训练奖励 | 首轮梯度范数 | 训练末 32 轮速度误差（厘米/秒） | 训练跌倒数 | 评测速度误差（厘米/秒） | 评测严格通过（每行 960 次） |",
              "|---|---:|---:|---:|---:|---:|"]
    for t, r in zip(training, totals):
        lines.append(f"| {AWARDS[t['arm']]} | {t['first_grad_norm_old']:.6f} → {t['first_grad_norm_new']:.6f} | "
                     f"{100*t['last32_speed_mae_old']:.3f} → {100*t['last32_speed_mae_new']:.3f} | "
                     f"{t['falls_old']} → {t['falls_new']} | {pair(r,'mean_track_mae_m_s',100,3)} | {pair(r,'exchange_joint')} |")
    return ("\n".join(lines) + "\n").encode()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--export", action="store_true")
    opt = parser.parse_args()
    time, training, panels, subgroups, totals = study()
    files = {"comparison.csv":csv_file(panels), "conditions.csv":csv_file(subgroups),
             "totals.csv":csv_file(totals), "learning.csv":csv_file(training),
             "tables.md":report(training, panels, subgroups, totals)}
    for name, data in files.items():
        if opt.export:
            (BASE / name).write_bytes(data)
        else:
            assert (BASE / name).read_bytes() == data, name
    print("Verified", time, "12 evaluations, 36 bindings, 3840 paired stopping cases")
    for x in totals:
        print(x["arm"], pair(x, "exchange_joint"), "lost/gained", x["lost"], x["gained"])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    main()
