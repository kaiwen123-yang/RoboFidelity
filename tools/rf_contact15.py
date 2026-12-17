"""Recover action-matched contact and tilt histories on the CPU 8015 diagnostic."""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import multiprocessing as mp
import os
from pathlib import Path
from statistics import median
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/d) for d in ("tools", "scripts", "studies/adaptive", ".")]
from tools import rf_policy_rollout as r

FILE = ROOT/"data/rf_contact15.json"
CACHE = ROOT/"local/rf_contact15"
LEGS = ("FL", "FR", "RL", "RR")
TH = 149.17486248*.10


def generate(job):
    """Observe every 2 ms. A full trace hash must match the untapped 20 ms run."""
    command_seed, noise_seed = job
    original = json.loads((r.FILE if command_seed == 8015 else r.FRESH).read_bytes())
    rule = "det" if noise_seed is None else "sample_front"
    name = "fixed-8015"
    expected, = [v for v in original["results"] if (v["name"], v["rule"], v["seed"]) == (name, rule, noise_seed)]
    r.schedules = fx.draw(torch.arange(32), torch.ones(32, dtype=torch.long), command_seed)
    r.require(r.schedules.tolist() == original["plan"], "schedule")
    points = np.zeros((32, 6000, 11), dtype=np.float32)
    counts = np.zeros(32, dtype=np.int32)
    indices = {}
    model, _ = fx.fresh()
    scratch = mj.MjData(model)
    feet = {model.geom(leg).id: j for j, leg in enumerate(LEGS)}
    spec = int(mj.mjtState.mjSTATE_INTEGRATION)
    buf = np.empty(mj.mj_stateSize(model, spec))

    class Tap:
        @staticmethod
        def MjData(m):
            data = mj.MjData(m)
            indices[id(data)] = len(indices)
            return data

        @staticmethod
        def mj_step(m, data, nstep):
            r.require(nstep == 100, "action clock")
            j = indices[id(data)]
            for _ in range(10):
                mj.mj_step(m, data, nstep=10)
                mj.mj_getState(m, data, buf, spec)
                mj.mj_setState(m, scratch, buf, spec)
                mj.mj_forward(m, scratch)
                w, x, y, z = data.qpos[3:7]
                row = points[j, counts[j]]
                row[:4] = fx.force(m, scratch, feet)
                row[4:8] = fx.force(m, data, feet)
                row[8:] = (2*(w*y-x*z), 2*(w*x+y*z), 1-2*(x*x+y*y))
                counts[j] += 1

    with patch.object(r, "mj", Tap):
        receipt = r.execute((name, rule, noise_seed))
    r.require(receipt == expected and len(indices) == 32, "trace mismatch")
    r.require(np.array_equal(counts, np.minimum(600, np.array(receipt["first"])+1)*10), "timing mismatch")
    r.require(not sum(w.number for w in scratch.warning) and np.isfinite(points).all(), "force diagnostics")
    np.savez_compressed(panel_path(job), points=points, counts=counts, trace=receipt["trace"])


def panel_path(job):
    return CACHE/f"{job[0]}-{job[1] or 'det'}.npz"


def produce(workers):
    global np, mj, torch, fx
    os.environ.update(CODEX_HOOK="0", CUDA_VISIBLE_DEVICES="-1", PROBE_POLICY="coupled",
                      RF_FIXTURE_ROOT=str(ROOT/"assets/go2"), OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    import collect as fx
    torch, np, mj = fx.torch, fx.np, fx.mj
    r.cfg, _ = r.inputs(ROOT/"assets/go2")
    r.fx, r.np, r.torch, r.mj = fx, np, torch, mj
    r.require(fx.TH == TH, "contact threshold")
    manifest = r.weights.read(r.weights.TABLE)
    r.weights.validate(manifest)
    row, = [z for z in manifest["models"] if z["name"] == "fixed-8015"]
    r.require(r.weights.verified(row, torch) == row, "checkpoint")
    cp = torch.load(r.weights.OUT/row["file"], weights_only=True, map_location="cpu")
    nn = torch.nn
    net = nn.Sequential(nn.Linear(45, 128), nn.ELU(), nn.Linear(128, 128), nn.ELU(), nn.Linear(128, 12))
    net.load_state_dict(cp["actor"])
    r.networks = {"fixed-8015": (net.eval(), cp["logstd"].exp())}
    CACHE.mkdir(exist_ok=True, parents=True)
    jobs = [(s, k) for s in (8015, 921705) for k in (None, *r.NOISE)]
    needed = [job for job in jobs if not panel_path(job).exists()]
    if needed:
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("fork")) as pool:
            list(pool.map(generate, needed))


def streak(mask, ms):
    """First 2-ms endpoint certifying a complete uninterrupted run."""
    import numpy as np
    ii = np.flatnonzero(~mask)
    reset = np.r_[-1, ii, len(mask)]
    k = np.flatnonzero(np.diff(reset) > ms//2)
    return int((reset[k[0]] + 1)*2 + ms) if k.size else None


def describe(points, offset=0):
    force = points[:, offset:offset+4]
    support = force >= TH
    code = support @ np.array([1, 2, 4, 8])
    run_start = np.flatnonzero(np.r_[True, np.diff(code) != 0])
    duration = np.diff(np.r_[run_start, len(code)]) * 2
    runs = [[int(code[i]), int(n)] for i, n in zip(run_start, duration) if n >= 10]
    diagonal = [state for state, _ in runs if state in (6, 9)]
    return dict(duration_ms=len(code)*2, stance_ms=(support.sum(0)*2).tolist(),
                impulse_proxy_Ns=(force.sum(0, dtype="f8")*.002).round(4).tolist(),
                diagonal_ms=2*int(((code == 6) | (code == 9)).sum()),
                side_ms=2*int(((code == 5) | (code == 10)).sum()),
                front_only_ms=2*int((code == 3).sum()), rear_only_ms=2*int((code == 12).sum()),
                one_ms=2*int((support.sum(1) == 1).sum()),
                three_plus_ms=2*int((support.sum(1) >= 3).sum()),
                none_ms=2*int((code == 0).sum()),
                diagonal_changes=sum(a != b for a, b in zip(diagonal, diagonal[1:])),
                runs=runs)


def profile(points, end):
    nose, roll = points[:, 8], points[:, 9]
    signals = {"nose": nose, "roll": roll}
    result = {k:streak(v >= np.sin(np.deg2rad(10.)), 20) for k, v in signals.items()}
    result.update(tilt5=streak(points[:, 10] <= np.cos(np.deg2rad(5.)), 20),
                  tilt10=streak(points[:, 10] <= np.cos(np.deg2rad(10.)), 20),
                  tilt15=streak(points[:, 10] <= np.cos(np.deg2rad(15.)), 20))
    for label, off in (("aligned", 0), ("retained", 4)):
        f = points[:, off:off+4]
        result[label] = {f"{exposure}_{ms}": [streak(mask[:, i], ms) for i in range(4)]
                         for exposure, mask in (("bearing", f >= TH), ("air", f < 1.))
                         for ms in (250, 300, 350)}
        result[label].update({f"front_only_{ms}": streak((f[:, :2] >= TH).all(1) & (f[:, 2:] < 1.).all(1), ms)
                              for ms in (20, 50, 100)})
        result[label].update({f"both_front_{ms}": streak((f[:, :2] >= TH).all(1), ms)
                              for ms in (80, 120, 160)})
    result["first_s"] = describe(points[:500])
    result["second_s"] = describe(points[500:1000])
    result["before_endpoint"] = describe(points[end-250:end])
    return result


def analyze():
    result = dict(schema="rf.contact.8015.v1", threshold_N=TH, leg_order=list(LEGS), panels={})
    for s, source in ((8015, r.FILE), (921705, r.FRESH)):
        prev = json.loads(source.read_bytes())
        for noise in (None, *r.NOISE):
            prior, = [v for v in prev["results"] if v["name"] == "fixed-8015" and
                      v["rule"] == ("det" if noise is None else "sample_front") and v["seed"] == noise]
            path = panel_path((s, noise))
            with np.load(path, allow_pickle=False) as f:
                data, lengths = f["points"], f["counts"]
                r.require(f["trace"].item() == prior["trace"], "motion trace mismatch")
            r.require((lengths >= 1000).all(), "incomplete second second")
            if noise is None:
                ends = lengths.copy()
                reference = prior["bits"]
            r.require((lengths >= ends).all(), "shorter control trajectory")
            rows = []
            for j, end in enumerate(ends):
                item = profile(data[j, :end], int(end))
                item.update(id=j, end_ms=int(end)*2, paired_fall=bool(reference[j] & 3),
                            actual_fall=bool(prior["bits"][j] & 3))
                rows.append(item)
            result["panels"][path.stem] = dict(command=s, noise=noise, source_trace=prior["trace"],
                                                points_sha256=sha256(data.tobytes()).hexdigest(), rows=rows)
    return result


def summarize(result):
    """Compare all matched controls up to the same observed event time."""
    panels = result["panels"]
    pairs = []
    survivors = []
    for s in (8015, 921705):
        for row in panels[f"{s}-det"]["rows"]:
            others = [panels[f"{s}-{k}"]["rows"][row["id"]] for k in r.NOISE]
            r.require(all(x["id"] == row["id"] and x["end_ms"] == row["end_ms"] for x in others),
                      "unpaired timestamps")
            if row["actual_fall"]:
                pairs.append((row, others))
            else:
                survivors.append(row)
    out = {}
    for key, rows in [("det_fall", [x for x, _ in pairs]), ("matched", [b for _, bs in pairs for b in bs]),
                      ("det_completed", survivors)]:
        d = out[key] = dict(n=len(rows))
        d["nose_before_roll"] = sum(x["nose"] is not None and x["roll"] is not None and
                                    x["nose"] < x["roll"] for x in rows)
        for h in ("first_s", "second_s", "before_endpoint"):
            d[h] = {k: median(x[h][k] for x in rows)
                    for k in ("diagonal_ms", "side_ms", "front_only_ms", "one_ms", "diagonal_changes")}
            d[h]["stance_ms"] = [median(x[h]["stance_ms"][j] for x in rows) for j in range(4)]
        for channel in ("aligned", "retained"):
            d[channel] = {}
            for event in ("both_front_120", "both_front_160", "front_only_20", "front_only_50", "front_only_100"):
                hits = [(x[channel][event], x) for x in rows if x[channel][event] is not None]
                d[channel][event] = dict(count=len(hits),
                    before=[sum(x[k] is not None and t < x[k] for t, x in hits)
                            for k in ("tilt5", "tilt10", "tilt15")],
                    median_ms=median([t for t, _ in hits] or [None]),
                    median_lead10_ms=median([x["tilt10"]-t for t, x in hits if x["tilt10"]] or [None]))
    out["det_shorter_diagonal"] = {h: sum(x[h]["diagonal_ms"] < y[h]["diagonal_ms"]
                                          for x, ys in pairs for y in ys)
                                    for h in ("first_s", "second_s", "before_endpoint")}
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--save", action="store_true")
    args = p.parse_args()
    produce(args.workers)
    result = analyze()
    if args.save:
        with FILE.open("x", encoding="utf8", newline="\n") as stream:
            json.dump(result, stream, allow_nan=False, separators=(",", ":"))
            stream.write("\n")
    else:
        from replay import compare
        compare(result, json.loads(FILE.read_bytes()))
    print("Verified eight panels and paired contact histories.")
    print(json.dumps(summarize(result), allow_nan=False))
