"""Offline Go2 clock replay. 'extract' needs archived PPO and probe inputs, 'check' does not."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from robofidelity import clock20
from tools import rf_speed_budget as budget
from tools.rf_speed_budget import check, read, sha, write

DEFAULT = ROOT / "data/clock20"
SEED = clock20.SEED
TRIALS = 256
BOUND = 2
UNIT = 512
ROLLOUT = 32


def bindings():
    return {str(p.relative_to(ROOT).as_posix()): sha(p) for p in (
        Path(__file__).resolve(), Path(clock20.__file__), Path(budget.__file__),
        ROOT / "tools/rf_speed_train.py")}


def extract(speed):
    """Reduce the archives to additive action costs before comparing clocks."""
    base = speed.parent / "behave18"
    cfg = speed / "budget"
    budget.verify(cfg)
    report = read(cfg / "report.json")
    check(sha(base / "design.json") == budget.DESIGN
          and sha(base / "models/local.json") == report["sources"]["model"], "panel source")
    heads = read(cfg / "heads.json")["heads"]
    schedules = read(cfg / "schedule.json")["schedules"]
    ppo, probes, sources = {}, {}, {}
    for r in (1, 2):
        name = f"r{r}-protected"
        source = speed / "results" / (name + ".json")
        row = read(source)
        run = speed / "run" / name
        end = read(run / "complete.json")
        blocks = [json.loads(line) for line in (run / "blocks.jsonl").read_bytes().splitlines()]
        check(row["proof"] == sha(run / "complete.json")
              and end["blocks"] == sha(run / "blocks.jsonl")
              and row["choices"] == [item["choices"] for item in blocks]
              and row["masks"] == end["masks"] == sha(run / "masks.bin")
              and row["training_source"] == row["source"] == sha(ROOT / "tools/rf_speed_train.py")
              and row["pretrained"] == report["heads"], "PPO source")
        x = np.asarray(row["choices"])
        first = 966001 + 8 * (r - 1)
        seeds = list(range(first, first + 8))
        check(row["name"] == name and row["mode"] == "protected" and row["seeds"] == seeds
              and x.shape == (8, 32, 2, 8) and row["high"] == x[:, :, 1].sum(1).tolist(), "PPO order")
        ppo[name] = dict(source=sha(source), proof=row["proof"], masks=row["masks"], seeds=seeds,
                         splits=row["split_calls"], substeps=row["substeps"],
                         votes=x[:, :, 0].reshape(256, 8).tolist())

    for update in budget.STEPS:
        key = "L" + str(update)
        table = budget.panel(base, "c02", update, sources)["L"]
        shape = (13, 8, 20, 16)
        vote = budget.decide(table["x"], heads[key]).reshape(shape)
        pred = budget.infer(table["x"], heads[key]["whole"])[..., 0].reshape(shape)
        event = table["tiers"].reshape(shape) > 0
        counts = [s["k16"] for s in schedules if
                  (s["family"], s["update"], s["method"]) == ("L", update, "dynamic")]
        check(np.array_equal(vote.sum(-1).reshape(-1, 20), counts), "registered vote counts")
        loss = table["cost"].mean(-1).reshape(*shape, 2)
        tail = table["tail"].reshape(*shape, 2)
        check(abs(np.where(vote, loss[..., 1], loss[..., 0]).mean()
                  - report["results"][key]["summary"]["dynamic"]["path"]) < 1e-12, "loss")
        probes[key] = dict(k16=(vote | event).sum(-1).tolist(), events=event.sum(-1).tolist(),
                           predicted_gain=pred.mean(-1).tolist(), path=loss.mean(-2).tolist(),
                           tail=tail.mean(-2).tolist())
        print("checked", key, "13 arms, 8 seeds, 20 sparse times, 16 worlds", flush=True)
    check(len(sources) == 26 and all(v == report["sources"][k] for k, v in sources.items()), "probes")
    return dict(schema="rf.clock20.input.1", sources=sources, arms=budget.ARMS,
                seeds=budget.SEEDS["c02"], indices=budget.INDICES,
                budget={k: sha(cfg / k) for k in ("heads.json", "report.json", "schedule.json")},
                ppo=ppo, probes=probes)


def stream(seed, n):
    return np.asarray([v for b in range((n + 15) // 16)
                       for v in clock20.thresholds(b, seed)])[:n]


def crossed_stream(seed, n):
    """Independent vector construction to check the GrayClock runtime."""
    thresholds = []
    for b in range((n + 15) // 16):
        if b % 32 == 0:
            key = f"RoboFidelity.cross.v1/{seed}/{b // 32}".encode("ascii")
            shift = hashlib.blake2s(key, digest_size=1).digest()[0] & 15
        gray = (b ^ (b >> 1)) & 15
        for j, value in enumerate(clock20.thresholds(b, seed)):
            stratum = clock20.REVERSE4[j ^ gray] ^ shift
            thresholds.append(32 * stratum + 1 + ((value - 1) % 32))
    return np.asarray(thresholds[:n])


def original(t, offset=0):
    return 8 + 16 * ((13 * t + offset) % 32)


def simulate(votes, bound=BOUND, seed=SEED, cls=clock20.PublicClock):
    clock = cls(votes.shape[1], bound=bound, seed=seed)
    mask = np.asarray([clock.step(row) for row in votes.tolist()])
    generate = crossed_stream if cls is clock20.GrayClock else stream
    raw = votes >= generate(seed, len(votes))[:, None]
    debt = (votes - UNIT * mask).cumsum(0)
    check(np.max(abs(debt)) <= bound * UNIT and debt[-1].tolist() == clock.debt
          and (raw != mask).sum(0).tolist() == clock.forced, "debt or override count")
    return mask


def matched(votes, proposal, quotas=None, bound=BOUND):
    """Use a donor's future per-lane quotas only in the offline controls."""
    cap = bound * UNIT
    out = np.empty_like(proposal)
    debt = np.zeros(votes.shape[1], dtype=int)
    for t, v in enumerate(votes):
        j = t % ROLLOUT
        owed = debt + v
        need = owed > cap
        forbid = owed - UNIT < -cap
        if quotas is not None:
            if j == 0:
                left = quotas[t // ROLLOUT].copy()
            # After this choice, 0 <= left <= number of remaining places.
            need |= left == ROLLOUT - j
            forbid |= left == 0
        check(not (need & forbid).any(), "infeasible quotas")
        out[t] = need | (proposal[t] & ~forbid)
        debt = owed - UNIT * out[t]
        if quotas is not None:
            left -= out[t]
    if quotas is not None:
        check(np.array_equal(by_rollout(out), quotas), "quota mismatch")
    return out


def by_rollout(mask):
    return mask.reshape(-1, ROLLOUT, mask.shape[-1]).sum(1)


def fixed_summary(votes, mask):
    n, w = mask.shape
    k = mask.sum(-1)
    hist = np.bincount(k, minlength=w + 1)
    debt = (votes - UNIT * mask).cumsum(0)
    splits = int(hist[1:-1].sum())
    # Every nonempty precision group runs 10 feedback graphs per action.
    high = [int(100 * hist[i]) for i in range(1, w + 1)]
    low = [int(50 * hist[w - i]) for i in range(1, w + 1)]
    steps = int(UNIT * 50 * (n * w + k.sum()))
    check(steps == UNIT * sum((j + 1) * (a + b) for j, (a, b) in enumerate(zip(high, low))),
          "width and work")
    return dict(high=int(k.sum()), splits=splits, width_hist=hist.tolist(),
                physics_graphs=10 * (n + splits), solver_batches_by_width=[high, low], substeps=steps,
                prefix_max=float(abs(debt).max() / UNIT), final_debt=(debt[-1] / UNIT).tolist(),
                vote_capture=float((votes * mask).sum() / votes.sum()),
                masks=hashlib.sha256(mask.astype("u1").tobytes()).hexdigest())


def summarize(values):
    a = np.asarray(values)
    return dict(mean=float(a.mean()), min=float(a.min()), max=float(a.max()),
                q05_q50_q95=np.quantile(a, [.05, .5, .95]).tolist())


def rank_mask(score, quota):
    rank = np.argsort(np.argsort(-score, axis=-1, kind="stable"), axis=-1, kind="stable")
    return rank < quota[..., None]


def independent_split(q, size):
    x = q / size
    return float(size * (1 - x.prod(-1) - (1 - x).prod(-1)).sum())

def continuous(row):
    v = np.asarray(row["votes"])
    n, w = v.shape
    check((n, w) == (256, 8) and v.min() >= 32 and v.max() <= 480, "PPO input")
    old = v >= original(np.arange(n))[:, None]
    raw = v >= stream(SEED, n)[:, None]
    crossed = v >= crossed_stream(SEED, n)[:, None]
    main = simulate(v)
    gray = simulate(v, cls=clock20.GrayClock)
    check(np.array_equal(gray, matched(v, crossed)), "Gray replay")
    check(np.array_equal(main, matched(v, raw)), "independent bounded rounding")
    # No membership affects the private decision, including a resumed lane.
    for cls, expected in ((clock20.PublicClock, main), (clock20.GrayClock, gray)):
        check(np.array_equal(expected[:, ::-1], simulate(v[:, ::-1], cls=cls)), "reorder")
        for i in range(w):
            check(np.array_equal(expected[:, i:i+1], simulate(v[:, i:i+1], cls=cls)), "solo")
            t = 31 + i
            debt = int(v[:t, i].sum() - UNIT * expected[:t, i].sum())
            resumed = cls(1, tick=t, debt=[debt])
            check([resumed.step([k])[0] for k in v[t:, i].tolist()] == expected[t:, i].tolist(),
                  "resume")
    records = {k: fixed_summary(v, m) for k, m in (
        ("recorded", old), ("scrambled", raw), ("bound1", simulate(v, 1)),
        ("bound2", main), ("bound4", simulate(v, 4)),
        ("crossed_bound2", gray), ("phase_bound2", matched(v, old)))}
    check(all(records["recorded"][k] == row[k] for k in ("masks", "splits", "substeps")),
          "recorded PPO replication")
    quota = by_rollout(main)
    common = stream(SEED, n).reshape(-1, 1, ROLLOUT)
    nested = rank_mask(-common, quota).transpose(0, 2, 1).reshape(n, w)
    split_floor = int(np.ptp(quota, axis=1).sum())
    props = dict(registered_phase=old, public=raw, crossed=crossed,
                 private=v >= np.stack([stream(SEED + s, n) for s in row["seeds"]], axis=1),
                 public_rank=nested)
    matched_rows = {}
    for name, proposal in props.items():
        m = matched(v, proposal, quota)
        rec = fixed_summary(v, m)
        check(rec["prefix_max"] <= BOUND and rec["splits"] >= split_floor
              and rec["substeps"] == records["bound2"]["substeps"], "matched budgets")
        matched_rows[name] = dict(rec, repairs=int((proposal != m).sum()))
    check(matched_rows["public"]["masks"] == records["bound2"]["masks"], "donor altered")
    unconstrained = fixed_summary(v, nested)
    check(unconstrained["splits"] == split_floor and np.array_equal(by_rollout(nested), quota),
          "attainable unconstrained split bound")

    # Changing the donor changes the number of forced repairs. Swap donor and recipient.
    proposals = {k: m for k, m in props.items() if k != "public_rank"}
    donors = {}
    for donor, donor_raw in proposals.items():
        own = matched(v, donor_raw)
        q = by_rollout(own)
        scores = {}
        for name, m in proposals.items():
            adjusted = matched(v, m, q)
            check(donor != name or np.array_equal(own, adjusted), "donor changed")
            z = fixed_summary(v, adjusted)
            check(z["prefix_max"] <= BOUND, "repair bound")
            scores[name] = z["splits"]
        donors[donor] = dict(quotas=q.tolist(), high=int(q.sum()), splits=scores)

    # Replay over a fixed set of external streams. These are not new training seeds.
    samples = {}
    for seed in range(SEED, SEED + TRIALS):
        proposal = v >= stream(seed, n)[:, None]
        for bound in (None, 1, 2, 4):
            mask = proposal if bound is None else simulate(v, bound, seed)
            stat = fixed_summary(v, mask)
            key = "scrambled" if bound is None else f"bound{bound}"
            samples.setdefault(key, []).append(
                [stat["high"], stat["splits"], stat["prefix_max"], int((mask != proposal).sum())])
        proposal = v >= crossed_stream(seed, n)[:, None]
        mask = simulate(v, seed=seed, cls=clock20.GrayClock)
        check(np.array_equal(mask, matched(v, proposal)), "independent Gray rounding")
        stat = fixed_summary(v, mask)
        samples.setdefault("crossed_bound2", []).append(
            [stat["high"], stat["splits"], stat["prefix_max"], int((mask != proposal).sum())])
    fields = ("high", "splits", "prefix_max", "forced")
    spread = {k: {f: summarize(z) for f, z in zip(fields, zip(*values))}
              for k, values in samples.items()}
    return dict(seeds=row["seeds"], target_high=float(v.sum() / UNIT),
                fixed_inputs=records, quota=quota.tolist(), capped_matched=matched_rows,
                independent_expected_splits=independent_split(quota, ROLLOUT),
                uncapped_minimum=unconstrained, streams=spread, donors=donors)


def sparse(row):
    """Use only observed indices. Omitted actions have unknown demand and unknown debt."""
    k = np.asarray(row["k16"]).clip(1, 15) * 32
    events = np.asarray(row["events"])
    gain = np.asarray(row["predicted_gain"])
    low, high = np.moveaxis(np.asarray(row["path"]), -1, 0)
    late_l, late_h = np.moveaxis(np.asarray(row["tail"]), -1, 0)
    check(k.shape == events.shape == low.shape == gain.shape == (13, 8, 20), "probe coverage")
    t = np.asarray(budget.INDICES)
    q = (k.sum(-1) + UNIT // 2) // UNIT
    floor = int(np.ptp(q, axis=1).sum())
    random = q[..., None] / len(t)
    reference = low + random * (high - low)
    # Paired resampling of the eight training seeds, carrying all arms/times with a seed.
    boot = np.random.default_rng(SEED).integers(8, size=(10000, 8))
    def evaluate(m):
        path = low + m * (high - low)
        gaps = (path - reference).mean(2)
        paired = gaps.mean(0)
        a, i = np.unravel_index(gaps.argmax(), gaps.shape)
        return dict(path=float(path.mean()), tail=float((late_l + m * (late_h - late_l)).mean()),
                    event_recall=float((events * m).sum() / events.sum()),
                    predicted_saved=float((m * gain).mean()), seed_gap=paired.tolist(),
                    path_gap_vs_random=float(paired.mean()), better=int((paired < 0).sum()),
                    paired95=np.quantile(paired[boot].mean(-1), [.025, .975]).tolist(),
                    worst=dict(arm=budget.ARMS[a], seed=budget.SEEDS["c02"][i], gap=float(gaps[a, i])))

    # All rankings know the full set of 20 sampled positions in advance.
    tau = stream(SEED, 160)[t]
    priorities = {"shared_rank": -tau, "phase_margin": k - original(t),
                  "public_margin": k - tau, "votes": k, "predicted": gain, "oracle": low - high}
    priorities["crossed_margin"] = k - crossed_stream(SEED, 160)[t]
    matched_rows = {}
    for name, score in priorities.items():
        m = rank_mask(score, q)
        splits = int((m.any(1) != m.all(1)).sum())
        check(np.array_equal(m.sum(-1), q) and splits >= floor, "sparse quota")
        matched_rows[name] = dict(evaluate(m), splits=splits)
    check(matched_rows["shared_rank"]["splits"] == floor and
          all(v["path"] >= matched_rows["oracle"]["path"] - 1e-12 for v in matched_rows.values()),
          "sparse reference")
    # Vary the old starting phase and the new public seed at the ACTUAL sparse indices.
    # This compares proposals only. Do not evolve a fictitious debt through 140 missing actions.
    alias = {}
    for name, thresholds in (
            ("phase", [original(t, j) for j in range(32)]),
            ("crossed", [crossed_stream(s, 160)[t] for s in range(SEED, SEED + TRIALS)]),
            ("scrambled", [stream(s, 160)[t] for s in range(SEED, SEED + TRIALS)])):
        observed, same = [], []
        for threshold in thresholds:
            m = k >= threshold
            observed.append([m.mean(), (m.any(1) != m.all(1)).sum(), np.where(m, high, low).mean()])
            aligned = rank_mask(k - threshold, q)
            check(np.array_equal(aligned.sum(-1), q), "fixed work")
            same.append([(aligned.any(1) != aligned.all(1)).sum(), np.where(aligned, high, low).mean()])
        alias[name] = dict(count=len(thresholds), proposal={
            f: summarize(z) for f, z in zip(("rate", "splits", "path"), zip(*observed))},
            matched_margin={f: summarize(z) for f, z in zip(("splits", "path"), zip(*same))})
    return dict(arms=13, seeds=8, ticks=20, choices=int(q.sum()), quota=q.tolist(),
                random=dict(evaluate(random), independent_expected_splits=independent_split(q, len(t)),
                            shared_expected_splits=floor), matched=matched_rows, aliases=alias)


def stress():
    # Correlate bounded demands with each of the three clocks.
    n = 512 * ROLLOUT
    a = original(np.arange(n))
    b = stream(SEED, n)
    c = crossed_stream(SEED, n)
    v = np.stack((a, a - 1, b, b - 1, c, c - 1, np.full(n, 128)), axis=1).clip(32, 480)
    out = {}
    for name, m in (("phase", v >= a[:, None]), ("scrambled", v >= b[:, None]),
                    ("bound2", simulate(v)), ("crossed", v >= c[:, None]),
                    ("crossed_bound2", simulate(v, cls=clock20.GrayClock))):
        debt = (v - UNIT * m).cumsum(0)
        out[name] = dict(peak=(abs(debt).max(0) / UNIT).tolist(),
                         final=(debt[-1] / UNIT).tolist(), high=m.sum(0).tolist(),
                         constant_128_phase_hits=m[:, -1].reshape(-1, 32).sum(0).tolist())
    return dict(ticks=n, columns=["phase", "phase_minus_one", "public", "public_minus_one",
                                "crossed", "crossed_minus_one", "128"],
                methods=out)


def replay(data):
    return dict(schema="rf.clock20.result.1", code=bindings(), seed=SEED, streams=TRIALS,
                bound=BOUND, stress=stress(),
                continuous={k: continuous(v) for k, v in data["ppo"].items()},
                sparse={k: sparse(v) for k, v in data["probes"].items()})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--speed", type=Path, help="D54 speed20, adjacent to behave18")
    p.add_argument("--out", type=Path, default=DEFAULT, help="output or local evidence directory")
    args = p.parse_args()
    source, result = args.out / "input.json", args.out / "report.json"
    if args.speed:
        check(os.getenv("CODEX_HOOK") == "0" and os.getenv("CUDA_VISIBLE_DEVICES") == "-1", "CPU only")
        check(not (source.exists() or result.exists()), "choose a fresh directory")
        args.out.mkdir(parents=True, exist_ok=True)
        write(source, extract(args.speed))
    data = read(source)
    rows = dict(replay(data), input=sha(source))
    if args.speed:
        write(result, rows)
    else:
        # Exact checks of the workload, selections and source bindings. Floating reductions
        # can differ in the final few bits across NumPy / CPU versions.
        def packed(d):
            return json.loads(json.dumps(d), parse_float=lambda f: round(float(f), 11))
        check(packed(rows) == packed(read(result)), "clock replay drift")
    for key, row in rows["continuous"].items():
        print(key, {k: [v["high"], v["splits"], v["prefix_max"]] for k, v in row["fixed_inputs"].items()})
    for key, row in rows["sparse"].items():
        print(key, row["choices"], {k: [v["splits"], v["path"]] for k, v in row["matched"].items()})
    print("verified", sha(source), sha(result))


if __name__ == "__main__":
    main()
