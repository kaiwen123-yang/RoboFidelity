"""Recompute development outcomes from signed D54 receipts and raw scoring records, without training."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import argparse
import json
import statistics as stats
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.rf_pool import check, read, sha
from tools.rf_reconcile26 import STEPS, score, timeline, signature
from tools import rf_handshare26 as hand, rf_relay26 as relay, rf_wide_eval

SEED = 271226
DRAWS = 20000


def summary(ref, test, quantity="difference"):
    """One row per time block; average repeated draws *inside* each private identity first."""
    import numpy as np
    a, b = map(lambda z: np.asarray(z, dtype=np.float64), (ref, test))
    check(a.shape == b.shape and a.ndim == 2 and len(a) and a.shape[1] >= 2, "paired sample")
    check(np.isfinite(a).all() and np.isfinite(b).all(), "missing subject")
    idx = np.random.default_rng(SEED).integers(a.shape[1], size=(len(a), DRAWS, a.shape[1]))
    def draw(x):
        return x[np.arange(len(x))[:, None, None], idx].mean((0, 2))
    if quantity == "ratio":
        check(np.all(a > 0), "nonpositive denominator")
        rep, value = draw(b)/draw(a), b.mean()/a.mean()
    else:
        check(quantity == "difference", "statistic")
        rep, value = draw(b-a), (b-a).mean()
    return dict(reference=float(a.mean()), candidate=float(b.mean()), estimate=float(value),
                interval95=np.quantile(rep, [.025, .975]).tolist(), measure=quantity,
                blocks=len(a), identities=int(a.size))


class Batch:
    """The manifest digest is pinned by the readback record on D54, or supplied by a verified zip."""
    def __init__(self, base, name):
        self.top = base/name
        self.name = name
        expected = read(ROOT/f"data/review{name[-2:]}/{name}.json")
        self.h = expected["plan"]
        check(sha(self.top/"plan.json") == self.h and read(self.top/"registration.json") == expected,
              name+" plan identity")
        self.plan = read(self.top/"plan.json")
        check(self.plan["jobs"] == expected["jobs"] and self.plan["source"] == expected["source"]
              and expected["deadline"] is None, name+" identity")
        md = self.top/"upload/members.json"
        if md.exists():
            self.files = read(md)
            self.ledger = read(self.top/"upload/verified.json")
            check(sha(md) == self.ledger["members"] and self.ledger["plan"] == self.h, name+" manifest")
        else:
            self.files = read(self.top/"members.json")
            self.ledger = {}
        end = self.item("lanes-complete.json")
        self.states = end["states"]
        check(self.states.keys() == self.plan["jobs"].keys() and end["plan"] == self.h, name+" terminal")

    def item(self, key, lines=False):
        p = self.top/key
        check(self.files[key] == {"bytes": p.stat().st_size, "sha256": sha(p)}, "data changed "+str(p))
        if lines:
            return [json.loads(x) for x in p.read_bytes().splitlines()]
        return read(p)

    def receipt(self, key):
        check(self.states[key] in ("done", "negative"), key+" no verdict")
        r = self.item(f"receipts/{key}.json")
        check(r["id"] == key and r["plan"] == self.h and r["job"] == self.plan["jobs"][key] and
              r["eligible"] == (self.states[key] == "done"), key+" drift")
        return r

    def info(self):
        return dict(plan=self.h, source=self.plan["source"], states=dict(Counter(self.states.values())),
                    members=len(self.files))


def raw_panel(batch, key, rel, digest, rows):
    path = f"runs/{key}/{rel}"
    data = batch.item(path)
    check(batch.files[path]["sha256"] == digest and len(rows) == 24 and data["mjwarp"] == "4.0.0"
          and data["physics_steps"] == 27648*60000 and len(data["rows"]) == 72, "panel scope")
    check(rf_wide_eval.reduce(data) == rows, "raw compact score")
    lookup = {r["seed"]: r for r in rows}
    check(len(lookup) == 24, "actor count")
    for r in data["rows"]:
        check(all(r[k] == lookup[r["seed"]][k] for k in ("actor", "method", "update", "checkpoint")),
              "actor panel")
    for r in rows:
        score(r)
    return data["rows"]


def scores(rows):
    check(len(rows) == 24, "cohort")
    return dict(accepted=sorted(r["seed"] for r in rows if score(r)),
                **{k: sum(r[k] for r in rows) for k in ("strict", "fall", "warnings", "joint_limit", "nonfinite")})


def decompose(raw):
    """Logical exclusions in a stated order, not attribution of causation."""
    counts = Counter()
    for row in raw:
        valid = (1 << 320)-1
        for k in ("full", "before", "dense_settled", "speed", "progress", "position_ok", "exchange_joint"):
            left = valid & int.from_bytes(bytes.fromhex(row["mask"][k]), "little")
            counts[k] += valid.bit_count()-left.bit_count()
            valid = left
        check(valid.bit_count() == row["strict"], "exclusive reasons")
        counts["success"] += valid.bit_count()
    check(sum(counts.values()) == 320*len(raw), "decomposition")
    return dict(counts)


def graph(batch):
    old = read(ROOT/"data/review26/long.json")["arms"]
    out = {}
    for b in (1, 2):
        anchor = old[f"b{b}-tile02"]
        for code in (2, 4):
            k = f"graph-{b}-{code}"
            t = batch.receipt(k)
            z = batch.receipt(k+"-report")
            trace = batch.item(f"runs/{k}/workers/blocks.jsonl", lines=True)
            check(len(trace) == 512 and all(row["tick"] == i for i, row in enumerate(trace, 1)), "updates")
            check(batch.files[f"runs/{k}/workers/blocks.jsonl"]["sha256"] == t["blocks"], "training digest")
            state = 0
            for i, row in enumerate(trace, 1):
                check([x["seed"] for x in row["lanes"]] == t["job"]["seeds"], "order")
                for x in row["lanes"]:
                    check(x["update"] == i, "private clock")
                    if i in STEPS:
                        ck = x["checkpoint"]
                        check(ck["sha256"] == t["checkpoints"][str(x["seed"])][str(i)] and
                              len(ck["identity"]) == 7, "saved state")
                        state += 1
            rows, clocks, signatures = {}, {}, []
            for i in STEPS:
                key = k+f"-u{i}"
                rec = batch.receipt(key)
                rec0, = rec["recorded"]
                raw = raw_panel(batch, key, "group0-rows.json", rec0["raw"], rec["rows"])
                rows[i] = {x["seed"]: x for x in rec["rows"]}
                check(set(rows[i]) == set(t["job"]["seeds"]), "coverage")
                for seed, x in rows[i].items():
                    check(x["update"] == i and t["checkpoints"][str(seed)][str(i)] == x["checkpoint"], "binding")
                    sec = rec0["returned"]-t["started_worker"]
                    check(sec == rec["clock"][str(seed)] and sec > t["train_s"], "delivery clock")
                    clocks[i, seed] = sec
                signatures.append(rec["matches"])
            actual = timeline(rows, clocks)
            check(signature(actual) == signature({p: z[p] for p in actual}), "timeline")
            per_id = {str(s): [x["strict"], x["fall"]] for s, x in rows[512].items()}
            if code == 2:
                check(t["exact"] and not t["first"] and sum(signatures) == 576 and
                      set(z["confirmations"]) == set(anchor["confirmations"]) and
                      all(v == anchor["final_per_seed"][s][:2] for s, v in per_id.items()), "long match")
            confirmed = sorted(v for u, v in actual["confirmations"].values())
            check(confirmed == z["deliveries"] and z["wall_s"] == max(clocks.values()), "wall")
            out[k] = dict(**scores(list(rows[512].values())), per_seed=per_id, first=actual["first"],
                          confirmations=actual["confirmations"], retained=actual["retained"], history=actual["history"],
                          work=t["work"], train_s=t["train_s"], components=t["spent"], audit_panels=sum(signatures),
                          snapshots=state, first_change=t["first"], judge_s=z["judge_s"], complete_s=z["wall_s"],
                          t7=confirmed[6] if len(confirmed) >= 7 else None, rate=z["rate"], excluding=decompose(raw))
    ref = [old[f"b{b}-tile02"] for b in (1, 2)]
    hi, lo = [[out[f"graph-{b}-{code}"] for b in (1, 2)] for code in (2, 4)]
    def sumfield(v, k):
        return sum(r[k] for r in v)
    def change(i, total):
        return summary(*[[[100*x[i]/total for _, x in sorted(row["per_seed"].items())]
                         for row in c] for c in (hi, lo)])
    old_t, new_t = sumfield(ref, "to_k_s"), sumfield(hi, "t7")
    common = [sorted(set(a["confirmations"]) & set(b["confirmations"])) for a,b in zip(hi, lo, strict=True)]
    return dict(arms=out, exact_02=dict(old=old_t, new=new_t, saving=1-new_t/old_t,
                train=[sumfield(ref, "train_s"), sumfield(hi, "train_s")],
                total=[sumfield(ref, "full_s"), sumfield(hi, "complete_s")]),
                coarser_04=dict(strict_pp=change(0, 960), fall_pp=change(1, 1152),
                                 both_confirmed=common, matched_t7=None if any(x["t7"] is None for x in lo) else sumfield(lo, "t7")))


def spin(batch):
    points = set(map(str, hand.POINTS))
    result = {}
    for key, task in batch.plan["jobs"].items():
        if task["kind"] not in ("full", "train") or batch.states[key] != "done":
            continue
        r = batch.receipt(key)
        check(len(r["observations"]) == 6 and r["decisions"] == 6*512*32*1024, "hand work")
        clocks, scores_by_seed, hard, lost_support = {}, {}, 0, 0
        for s, agent in r["observations"].items():
            check(set(r["evaluation"][s]) == points == set(agent["saved"]) and
                  set(agent["evidence"]) == points | {"1"} and len(agent["progress"]) == 512,
                  "hand coverage")
            check(not agent["warnings"]["capacity_or_invalid"], "invalid hand state")
            entries = r["evaluation"][s]
            by_step = {}
            prev = r["seconds_gpu"]
            for u in map(str, hand.POINTS):
                path = f"runs/{key}/{r['locations'][s]}/{s}/evaluation-{u}.json"
                rows = batch.item(path)
                note = entries[u]
                check(note["signature"] == signature(rows) and note["sha256"] == batch.files[path]["sha256"],
                      "hand signature")
                for row in rows:
                    hand.validate_panel(row)
                check(hand.qualified(rows) == note["qualified"] and prev < note["clock"] <= r["complete_s"],
                      "hand clock")
                prev = note["clock"]
                by_step[u] = [*(x["success"] for x in rows), sum(x["drop"] for x in rows),
                              sum(x["limit"] for x in rows), note["qualified"]]
                if u == "512":
                    for panel in rows:
                        x = panel["per_case"]
                        hard += sum(z < 3.141592653589793 for z in x["support_yaw"])
                        lost_support += sum(z < 10 for z in x["hold"])
            scores_by_seed[s] = by_step
            clocks[s] = hand.passing(entries)
        delivery = sorted(t for t in clocks.values() if t is not None)
        t4 = delivery[3] if len(delivery) >= 4 else None
        check(r["confirmations"] == clocks and len(delivery) == r["confirmed"] and t4 == r["t4"],
              "hand delivery")
        result[key] = dict(mode=r["mode"], complete_s=r["complete_s"], train_s=r["seconds_gpu"],
                           confirmations=clocks, n=r["confirmed"], retained=r["kept"], t4=t4,
                           scores=scores_by_seed, insufficient_yaw=hard, insufficient_hold=lost_support,
                           workers=r["workers"])
    for key, task in batch.plan["jobs"].items():
        if task["kind"] not in ("comparison", "compare") or batch.states[key] not in ("done", "negative"):
            continue
        audit = hand.compare(*(batch.receipt(name) for name in task["needs"]))
        rec = batch.receipt(key)
        check(all(signature(rec[k]) == signature(v) for k, v in audit.items()), "comparison drift")
        result[key] = audit
    costs = {}
    for k, task in batch.plan["jobs"].items():
        if task["kind"] in ("probe", "pilot") and batch.states[k] == "done":
            mode = task["mode"]
            costs[mode] = costs.get(mode, 0.) + batch.receipt(k)["seconds_gpu"]
    return dict(arms=result, pilots_s=costs, success_columns=["panel1", "panel2", "drop", "limit", "pass"],
                warnings="Yaw and hold failures can overlap. Failed timing goals remain null.")


def handgpu(batch):
    out = {}
    for k, task in batch.plan["jobs"].items():
        if task["kind"] != "judge":
            continue
        tr = batch.receipt(task["needs"][0])
        q = batch.receipt(k)
        series = {}
        for pt, rows in q["scores"].items():
            if task["task"] == "spin":
                for row in rows:
                    hand.validate_panel(row)
            check([r["scenario"] for r in rows] == list(hand.PANELS) and all(
                  r["judge_ms"] == 1 and r["n"] == 32 and r["task"] == task["task"] for r in rows), "judge")
            series[pt] = {x: sum(z[x] for z in rows) for x in ("success", "drop", "limit", "goals", "double_goal")}
            if task["task"] == "spin":
                series[pt]["later_threshold"] = hand.qualified(rows)
        out[k] = dict(scores=series, inside_s=tr["inside_s"], warnings=tr["warning_counts"], seed=task["seed"])
    return out


def forking(batch):
    """Compare by parent, keeping optimization orders paired. No per-case independence."""
    seeds = list(range(2319025, 2319049))
    tenure = batch.name == "tenure26"
    pairs = {}
    for age in (64, 256, 448):
        def fork(s):
            k = f"branches-{s}-{age}" if tenure else f"fork-{age}-{s}"
            row = batch.receipt(k)
            check(row["job"]["seed"] == s and row["job"]["age"] == age, "matched CPU parent")
            return row
        branches = [fork(s) for s in seeds]
        ratios = {}
        for key in branches[0]["table"]:
            code = key.split("-")[0]
            ref = code+("-random32" if tenure else "-random")
            def numbers(which):
                return [stats.mean(y["actor_sse"] for y in q["table"][which]["metrics"]) for q in branches]
            check(all(len(x["table"][key]["metrics"]) == 3 for x in branches), "three orders")
            ratios[key] = summary([numbers(ref)], [numbers(key)], "ratio")
        pairs[age] = ratios
    checks = [[batch.receipt(f"screen-{s}-{i}") for i in range(3)] for s in seeds]
    behaviors = {}
    for k in checks[0][0]["scores"]:
        r = {}
        for which, denominator in (("strict", 30), ("fall", 36), ("joint_limit", 36)):
            def sample(arm):
                return [[row["scores"][arm][which] for row in order] for order in checks]
            values = sample(k)
            r[which] = sum(sum(y) for y in values)
            r[which+"_by_order"] = list(map(sum, zip(*values, strict=True)))
            if k != "high":
                ref = k.split("-")[0]+("-random32" if tenure else "-random")
                def rate(arm):
                    return [[100*stats.mean(v)/denominator for v in sample(arm)]]
                r[which+"_vs_random_pp"] = summary(rate(ref), rate(k))
        behaviors[k] = r
    return dict(actor_sse_over_random=pairs, screens=behaviors,
                screen_denominators=dict(stop=2160, all=2592, parents=24, orders=3))


def residual(batch):
    groups = {}
    for k in batch.plan["jobs"]:
        if not k.startswith("b"):
            continue
        b, dt, mode = k.split("-")
        r = batch.receipt(k)
        groups.setdefault(dt, {}).setdefault(mode, {})[b] = dict(
            steps=r["job"]["steps"], fallback=r["fallback"], actions=sum(
                x["cost"]["general_actions"] for x in r["trace"]), warnings=r["warnings"],
            rollout_s=r["phases"]["rollout_s"], inside_s=r["inside_s"],
            touched=r["touches"], positive=r["positives"], first=r["prior_diff"]["first"])
    return groups


def endpoint(batch, name):
    r = batch.receipt("judge-"+name)
    z = batch.receipt("d1-"+name)
    check(z["decisions"] == 24*512*32*64 and r["job"]["source"] == z["id"], "work")
    proof, = r["summaries"]
    raw = raw_panel(batch, r["id"], "scores-0-rows.json", proof["raw"], r["rows"])
    s = scores(r["rows"])
    for x in r["rows"]:
        ck = z["outputs"][str(x["seed"])]["checkpoint"]
        check(ck["actor"] == x["actor"] and ck["sha256"] == x["checkpoint"] and
              x["update"] == 512, "weights")
    check(set(r["both"]) == set(s["accepted"]) & set(r["anchor_pass"]), "retention")
    s.update(batch=batch.name, train_s=z["inside_s"], backend=z["backend"], phases=z["phases"],
             costs=z["costs"], training_warn=z["warnings"], exam_s=r["elapsed_s"], returned_s=r["returned_s"],
             anchor=r["anchor_pass"], both=r["both"], exclusion=decompose(raw),
             by_id={x["seed"]: [x["strict"], x["fall"]] for x in r["rows"]})
    return s


def overnight(base):
    names = ("long26", "handgpu26", "handshare26", "tenure26", "exchange26", "residual26", "e26", "relay26")
    batches = {k: Batch(base, k) for k in names}
    ev = batches["e26"]
    chosen = ev.receipt("select")
    check(all(ev.receipt(k)["matched"] == 72 for k in chosen["job"]["needs"]), "judge")
    joint = batches["relay26"]
    return dict(scope="Development only. 95% paired percentile intervals, no multiplicity correction. No B3 credit.",
                seed=SEED, repeats=DRAWS, manifests={k:v.info() for k,v in batches.items()},
                long=graph(batches["long26"]), handgpu=handgpu(batches["handgpu26"]),
                spin=spin(batches["handshare26"]), tenure=forking(batches["tenure26"]),
                exchange=forking(batches["exchange26"]), residual=residual(batches["residual26"]),
                e26=dict(selected=chosen["selected"], costs=chosen["process_s"]),
                original_replay={m: endpoint(joint, m) for m in relay.METHODS if joint.states["judge-"+m] == "done"},
                routes={k:joint.receipt(k)["tested"] for k in ("route-4","route-10")})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    result=overnight(args.directory)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open("x",encoding="utf8",newline="\n") as f:
        json.dump(result,f,sort_keys=True,allow_nan=False)
        f.write("\n")
