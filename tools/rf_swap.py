"""CPU replay of equal-quota seat exchanges, on the pinned 8011 panels only.

The two reward treatments run in separate child processes. No training, GPU,
solver execution or checkpoint writes. Use --save once or --check to replay.
"""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import csv
from hashlib import sha256
import io
import json
import math
import os
from pathlib import Path
import random
import runpy
import statistics
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import FunctionType

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "data/rf_swap"
WORLD, QUOTA, STEPS, BLOCK = 16, 4, 320, 32
SEEDS = {"development": 84031, "held_out": 84032}
EPS, TIE = 1e-20, 1e-12
FIELDS = ["split", "layout", "time", "out", "in", "gain_F", "gain_Q", "predicted_F"]


def layouts(seed):
    """Four 4-seat anchors. Each world participates once in each of two passes."""
    rng = random.Random(seed)
    rounds = [[] for _ in range(4)]
    for _ in range(STEPS):
        for p in range(2):
            ids = list(range(WORLD))
            rng.shuffle(ids)
            for g in range(2):
                group = ids[g*8:g*8+8]
                rounds[2*p+g].append(list(zip(group[:4], group[4:], strict=True)))
    return rounds


def signs(values):
    if not all(math.isfinite(v) for v in values):
        raise ValueError("nonfinite gain")
    return dict(improved=sum(x > TIE for x in values), worse=sum(x < -TIE for x in values),
                tied=sum(abs(x) <= TIE for x in values))


def evaluate_swaps(step, td, labels, refs, split):
    """Recompute each one-seat intervention on a full 32 by 16 block."""
    import torch as t
    gains = []
    rows = {r: [] for r in refs}
    audit = []
    for layout, pairs in enumerate(layouts(SEEDS[split])):
        print(os.environ["PROBE_POLICY"], split, "layout", layout, file=sys.stderr, flush=True)
        source = t.tensor([[a for a, _ in group] for group in pairs])
        anchor = t.zeros((STEPS, WORLD), dtype=t.bool).scatter_(1, source, True)
        err = t.where(anchor, td["H"], td["L"])
        lab = t.where(anchor[..., None], labels["H"], labels["L"])
        for i in range(0, STEPS, BLOCK):
            original = step(i, err, lab)[1]
            if not t.equal(original, step(i, err, lab)[1]):
                raise ValueError("the virtual Adam step did not repeat")
            def distances(x):
                return {r: float((x-v[i//BLOCK]).square().sum() /
                                 (v[i//BLOCK].square().sum() + EPS)) for r, v in refs.items()}
            baseline = distances(original)
            def perturb(changes):
                for at, a, b in changes:
                    err[at, a], lab[at, a] = td["L"][at, a], labels["L"][at, a]
                    err[at, b], lab[at, b] = td["H"][at, b], labels["H"][at, b]
                trial = distances(step(i, err, lab)[1])
                for at, a, b in changes:
                    err[at, a], lab[at, a] = td["H"][at, a], labels["H"][at, a]
                    err[at, b], lab[at, b] = td["L"][at, b], labels["L"][at, b]
                return {r: baseline[r]-trial[r] for r in refs}
            batch = [(at, a, b) for at in range(i, i+BLOCK) for a, b in pairs[at]]
            delta = [perturb([change]) for change in batch]
            gains.extend((layout, *change, d) for change, d in zip(batch, delta, strict=True))
            if split == "held_out":
                # No seat occurs twice within a layout and time. Joint exchanges
                # remain feasible. Choose using F only, then rescore unchanged in Q.
                best = max(range(len(delta)), key=lambda j: delta[j]["F"])
                take = [j for j, d in enumerate(delta) if d["F"] > TIE]
                joint = perturb([batch[j] for j in take])
                for r in refs:
                    rows[r].append([layout, i//BLOCK, baseline[r], delta[best][r],
                                    len(take), sum(delta[j][r] for j in take), joint[r]])
            if not t.equal(original, step(i, err, lab)[1]):
                raise ValueError("undo failed")
            audit.append(baseline["F"])
    return gains, rows, audit


def replay(policy):
    from replay import ADAPTIVE, compare
    from assets import MANIFEST
    import numpy as np
    import torch as t
    sys.path[:0] = [str(ADAPTIVE), str(ROOT / "scripts"), str(ROOT)]
    sys.argv = ["virtual_step.py", str(ROOT / "assets/panels")]
    with redirect_stdout(io.StringIO()):
        env = runpy.run_path(str(ADAPTIVE / "virtual_step.py"))
    saved = Path(f"virtual_{policy}.json")
    compare(json.loads(saved.read_bytes()), json.loads((ADAPTIVE / saved).read_bytes()))
    from event_budget import priority
    from robofidelity.risk import features
    z = env["z"]
    arms = "LHFQ" if policy == "coupled" else "LHF"
    if (env["mode"] != policy or z["ids"].tolist() != list(range(0, 64, 2))
            or any(z[k+"term"].any() for k in arms)):
        raise ValueError("incorrect input identity, layout or terminal events")
    panel = "sensitivity_" + ("sync" if policy == "coupled" else "check") + ".npz"
    identity = MANIFEST["bundles"]
    result = dict(panel=panel, panel_sha256=identity["learning-panels.zip"]["members"][panel][1],
                  weights_sha256=identity["go2-inputs.zip"]["members"][f"review2/{policy}.pt"][1],
                  splits={})
    log = io.StringIO()
    writer = csv.writer(log, lineterminator="\n")
    writer.writerow(FIELDS)
    for split, part in (("development", slice(0, 16)), ("held_out", slice(16, 32))):
        # The frozen function reads o, raw and z['old'][:,16:] from globals.
        # Rebind only these inputs to the matching half. Its other-panel probe
        # is reporting-only and cannot enter the virtual displacement.
        fn = env["step"]
        scope = dict(fn.__globals__, o=z["obs"][:, part], raw=z["raw"][:, part],
                     z={"old": t.cat([z["old"][:, part]]*2, 1)})
        step = FunctionType(fn.__code__, scope)
        td = {k: env["td"][k][:, part] for k in arms}
        labels = {k: z[k+"lab"][:, part] for k in arms}
        ref_names = "FQ" if "Q" in arms and split == "held_out" else "F"
        indices = range(0, STEPS, BLOCK)
        benchmarks = {r: [step(i, td[r], labels[r]) for i in indices] for r in ref_names}
        refs = {r: [u[1] for u in vals] for r, vals in benchmarks.items()}
        norms = {r: [float(u.norm()) for u in vals] for r, vals in refs.items()}
        if min(min(v) for v in norms.values()) < 1e-10:
            raise ValueError("near-zero reference displacement")
        gains, joint, bases = evaluate_swaps(step, td, labels, refs, split)
        result["splits"][split] = dict(
            reference_norms=norms, anchor_D_F=bases,
            outcomes={r: signs([g[r] for *_, g in gains]) for r in refs})
        if split == "development":
            target = t.zeros((STEPS, WORLD), dtype=t.float64)
            for layout, at, a, b, d in gains:
                target[at, a] -= d["F"]/2
                target[at, b] += d["F"]/2
                writer.writerow([split, layout, at, a, b, d["F"], "", ""])
            x = features(z)
            boundary = (31-t.arange(STEPS) % 32).float()[:, None, None].expand(-1, WORLD*2, -1)/31
            def predict(channels, y):
                key = channels[:, :16].flatten(0, 1).contiguous()
                query = channels[:, 16:].flatten(0, 1)
                out = []
                for batch in query.split(256):
                    order = t.argsort(t.cdist(batch, key), dim=1, stable=True)[:, :32]
                    out.append(y.flatten()[order].mean(1))
                return t.cat(out).reshape(STEPS, WORLD)
            full = t.cat((x, boundary), dim=2)
            pred = predict(full, target)
            masks = {"signed": env["sel"](pred),
                     "no_boundary": env["sel"](predict(x, target)),
                     "no_history": env["sel"](predict(t.cat((full[:, :, :8], full[:, :, 23:]), 2), target)),
                     "unsigned": env["sel"](predict(full, target.abs()))}
            continue
        for layout, at, a, b, d in gains:
            writer.writerow([split, layout, at, a, b, d["F"], d.get("Q", ""), float(pred[at,b]-pred[at,a])])
        result["opportunity"] = joint
        result["direction"] = {}
        for r in refs:
            actual = [d[r] for *_, d in gains]
            estimated = [float(pred[at,b]-pred[at,a]) for _, at, a, b, _ in gains]
            chosen = [v for v, p in zip(actual, estimated, strict=True) if p > TIE]
            result["direction"][r] = dict(predicted_positive=signs(chosen),
                correct=sum(a*b > 0 and min(abs(a), abs(b)) > TIE for a, b in zip(actual, estimated, strict=True)),
                informative=sum(min(abs(a), abs(b)) > TIE for a, b in zip(actual, estimated, strict=True)))
        if "Q" in refs:
            result["reversals_F_Q"] = sum(d["F"]*d["Q"] < 0 and min(abs(d["F"]), abs(d["Q"])) > TIE
                                           for *_, d in gains)
        inputs = [z[k][:,part].tolist() for k in ("stop", "held", "last_sign")]
        inputs.append((z["hist_min"][:,part] >= env["TH"]).tolist())
        ranks = t.tensor([[priority(*a) for a in zip(*row, strict=True)] for row in zip(*inputs, strict=True)])
        masks.update(event=env["sel"](ranks), exchange=env["sel"]((ranks == 2).float()),
                     td=env["masks"]["td"], velocity=env["masks"]["velocity"],
                     score=env["masks"]["score"], low=t.zeros_like(pred, dtype=t.bool),
                     high=t.ones_like(pred, dtype=t.bool))
        masks.update({f"rnd{i}":env["masks"][f"rnd{i}"] for i in range(32)})
        result["choices"] = {}
        for name, m in masks.items():
            if name not in ("low", "high") and not (m.sum(1)==QUOTA).all():
                raise ValueError("wrong quota")
            err = t.where(m, td["H"], td["L"])
            lab = t.where(m[...,None], labels["H"], labels["L"])
            trial = [step(i, err, lab) for i in indices]
            row = result["choices"][name] = {"mask_sha256":sha256(m.numpy().tobytes()).hexdigest()}
            for r in refs:
                metrics = []
                for a, b in zip(trial, benchmarks[r], strict=True):
                    absolute = float((a[1]-b[1]).norm())
                    metrics.append([absolute**2/(float(b[1].square().sum())+EPS),
                                    absolute, env["measure"](a,b)[3]])
                row[r] = metrics
                if r == ("Q" if policy == "coupled" else "F") and name in ("score","td","velocity"):
                    np.testing.assert_allclose(np.sqrt(np.array(metrics)[:,0]),
                                               [b[r][name][1] for b in env["blocks"]])
    Path("swaps.csv").write_text(log.getvalue(), encoding="utf-8")
    return result


def main():
    from assets import verify_installed
    from replay import compare
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--save", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if not __debug__ or os.name != "posix":
        raise RuntimeError("Use Linux/WSL without -O")
    for bundle in ("learning-panels.zip", "go2-inputs.zip"):
        verify_installed(bundle)
    report = dict(seed=8011, update=512, block_length=BLOCK, steps=STEPS, worlds=WORLD,
                  quota=QUOTA, seeds=SEEDS, epsilon=EPS, tie=TIE,
                  steps_ms=dict(L=.4,H=.2,F=.1,Q=.05),
                  metrics=["relative_squared_actor_step_error", "absolute_actor_step_error", "KL_ref_to_trial"],
                  opportunity_columns=["layout", "block", "baseline_D", "best_F_swap_gain",
                                       "positive_F_count", "sum_single_gains", "joint_gain"],
                  scope="Fixed H prefixes, one virtual Adam step. No tolerance, training or speed result.")
    files = {}
    for policy in ("coupled", "peak"):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", CODEX_HOOK="0", OMP_NUM_THREADS="1",
                   OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", PROBE_POLICY=policy,
                   RF_FIXTURE_ROOT=str(ROOT / "assets/go2"))
        with TemporaryDirectory(prefix="rf-swap-") as temp:
            raw = subprocess.check_output([sys.executable, "-B", str(Path(__file__).resolve()),
                                           "--child"], env=env, cwd=temp)
            files[policy+".csv"] = (Path(temp)/"swaps.csv").read_bytes()
            report[policy] = json.loads(raw)
            report[policy]["csv_sha256"] = sha256(files[policy+".csv"]).hexdigest()
    files["summary.json"] = (json.dumps(report, allow_nan=False, separators=(",", ":"))+"\n").encode()
    if args.save:
        OUTPUT.mkdir(exist_ok=False)
        for name, data in files.items():
            with (OUTPUT/name).open("xb") as out:
                out.write(data)
    if args.check:
        compare(report, json.loads((OUTPUT/"summary.json").read_bytes()))
        for name in ("coupled.csv", "peak.csv"):
            if files[name] != (OUTPUT/name).read_bytes():
                raise ValueError(f"swap rows differ in {name}")
    for p in ("coupled", "peak"):
        for name, entry in report[p]["choices"].items():
            if not name.startswith("rnd"):
                print(p, name, {r: statistics.median(v[0] for v in entry[r]) for r in ("F","Q") if r in entry})


if __name__ == "__main__":
    if sys.argv[1:] == ["--child"]:
        policy = os.environ["PROBE_POLICY"]
        if policy not in ("coupled", "peak") or os.environ.get("CUDA_VISIBLE_DEVICES") != "-1":
            raise ValueError("Expected CPU replay")
        print(json.dumps(replay(policy), allow_nan=False))
    else:
        main()
