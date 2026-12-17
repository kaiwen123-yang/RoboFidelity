"""Shift 32-action cuts over the same clock disagreements. CPU virtual updates only."""
from __future__ import annotations
import argparse
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import runpy
from statistics import median
import sys
from tempfile import TemporaryDirectory
from types import FunctionType

ROOT = Path(__file__).resolve().parents[1]
FILE = ROOT/"data/rf_clock_phase.json"
RHO = .99 * .95
FIELDS = ("gae", "normalized", "actor_gradient", "adam_displacement")


def starts(a, b, phase):
    """Only complete, nonoverlapping blocks. Never wrap endpoint samples."""
    if not (0 <= phase < 32 and 0 <= a < 320 and 0 <= b < 320 and 1 <= abs(a-b) <= 3):
        raise ValueError("invalid paired event")
    points = sorted({t - (t-phase) % 32 for t in (a, b)})
    return tuple(points) if points[0] >= 0 and points[-1] <= 288 else ()


def squared(a, b, phase):
    points = starts(a, b, phase)
    if not points:
        raise ValueError("incomplete block")
    total = 0.
    for i in points:
        value = 0.
        for t in reversed(range(i, i+32)):
            value = 1.6*((t == a)-(t == b)) + RHO*value
            total += value**2
    return total


def project(a, b, phase, start):
    """Encode a cut-dependent GAE perturbation for two *fixed* 32-row blocks."""
    g = [0.] * 64
    for i in starts(a, b, phase):
        value = 0.
        for t in reversed(range(i, i+32)):
            value = 1.6*((t == a)-(t == b)) + RHO*value
            if value:
                if not 0 <= t-start < 64:
                    raise ValueError("support outside fixed blocks")
                g[t-start] = value
    # Invert the fixed block recurrence. This is a synthetic control, not a reward.
    return [v - (RHO*g[j+1] if j % 32 != 31 else 0.) for j, v in enumerate(g)]


def summarize(pairs):
    out = {}
    for j, name in enumerate(FIELDS):
        ratios = []
        worse = []
        ties = 0
        above_all = 0
        for pair in pairs:
            yes = set(pair["crossing"])
            values = [v[j] for v in pair["phase_rows"]]
            c = [values[i] for i in yes]
            w = [x for i, x in enumerate(values) if i not in yes]
            if median(w) <= 0:
                raise ValueError("zero median, cannot interpret ratio")
            ratio = median(c)/median(w)
            ratios.append(ratio)
            above_all += min(c) > max(w)
            ties += ratio == 1.
            if ratio < 1.:
                worse.append([*pair["world_original_aligned"], ratio])
        out[name] = dict(larger=len(pairs)-len(worse)-ties, smaller=len(worse), tied=ties,
                         all_cross_above_all_within=above_all, exceptions=worse,
                         ratio_min_median_max=[min(ratios), median(ratios), max(ratios)])
    return out


def analyze():
    os.environ.update(CUDA_VISIBLE_DEVICES="-1", PROBE_POLICY="coupled", CODEX_HOOK="0",
                      RF_FIXTURE_ROOT=str(ROOT/"assets/go2"))
    sys.path[:0] = [str(ROOT/d) for d in ("tools", "scripts", "studies/adaptive")]
    from assets import verify_installed, MANIFEST
    from event_clock import audit, ordered_pairs
    from replay import compare
    import numpy as np
    import torch
    verify_installed("go2-inputs.zip")
    receipt = audit()  # includes archive and equality checks on state, actions and values
    compare(receipt, json.loads((ROOT/"data/event_clock.json").read_bytes()))
    folder = ROOT/"assets/panels"
    with np.load(folder/"sensitivity_v1.npz") as a, np.load(folder/"sensitivity_sync.npz") as b:
        stop = a["stop"][:, 16:]
        ids = a["ids"][16:]
        signed = [-z["last_sign"][:, 16:]*z["Hsw"][:, 16:] for z in (a, b)]
    edges = []
    segment = stop.cumsum(axis=0)
    for w in range(16):
        for sign in (-1, 1):
            for group in np.unique(segment[~stop[:, w], w]):
                mask = segment[:, w] == group
                u, v = [np.flatnonzero(mask & (s[:, w] == sign)) for s in signed]
                edges += [(w, i, j) for i, j in ordered_pairs(u, v, 3) if i != j]
    if len(edges) != 60:
        raise ValueError("unexpected pair count")
    before = Path.cwd(), sys.argv
    with TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
        try:
            os.chdir(temp)
            sys.argv = ["virtual_step.py", str(folder)]
            env = runpy.run_path(str(ROOT/"studies/adaptive/virtual_step.py"))
            compare(json.loads(Path("virtual_coupled.json").read_bytes()),
                    json.loads((ROOT/"studies/adaptive/virtual_coupled.json").read_bytes()))
        finally:
            os.chdir(before[0])
            sys.argv = before[1]
    fn = env["step"]
    # Only shorten the post-update probe, which never enters loss or Adam.
    step = FunctionType(fn.__code__, dict(fn.__globals__, probe=env["probe"][:1]))
    base = env["td"]["H"][:, 16:].clone()
    labels = env["z"]["Hlab"][:, 16:]
    cache = {}

    def collect(i, td):
        g, dx = step(i, td, labels)[:2]
        adv = td[i:i+32].clone()
        for t in range(30, -1, -1):
            adv[t] += RHO*adv[t+1]
        return ((adv - adv.mean())/(adv.std()+1e-8)).double(), g, dx

    kept, controls, dropped = [], [], []
    for w, a, b in edges:
        descriptor = [int(ids[w]), a, b]
        if not all(starts(a, b, phase) for phase in range(32)):
            dropped.append(descriptor)
            continue
        if signed[1][a, w] != 0 or signed[0][b, w] != 0:
            raise ValueError("overlap")
        td = base.clone()
        td[a, w] += 1.6
        td[b, w] -= 1.6
        start = min(min(a, b)-31, 256)
        rows, fixed, cross = [], [], []
        for phase in range(32):
            points = starts(a, b, phase)
            if len(points) == 2:
                cross.append(phase)
            row = [squared(a, b, phase), 0., 0., 0.]
            for i in points:
                if i not in cache:
                    cache[i] = collect(i, base)
                for j, (x, y) in enumerate(zip(cache[i], collect(i, td)), 1):
                    row[j] += float((x-y).square().sum())
            rows.append(row)
            pulse = torch.tensor(project(a, b, phase, start), dtype=base.dtype)
            control = base.clone()
            control[start:start+64, w] += pulse
            fixed_row = [row[0], 0., 0., 0.]
            for i in (start, start+32):
                if i not in cache:
                    cache[i] = collect(i, base)
                if torch.equal(control[i:i+32], base[i:i+32]):
                    continue
                for j, (x, y) in enumerate(zip(cache[i], collect(i, control)), 1):
                    fixed_row[j] += float((x-y).square().sum())
            fixed.append(fixed_row)
        kept.append(dict(world_original_aligned=descriptor, crossing=cross, phase_rows=rows))
        controls.append(dict(world_original_aligned=descriptor, crossing=cross, phase_rows=fixed, start=start))
    for i in (min(cache), max(cache)):
        if not all(torch.equal(a, b) for a, b in zip(cache[i], collect(i, base))):
            raise ValueError("unperturbed block did not repeat")
    by_gap = {}
    for gap in [1, 2, 3]:
        sub = [p for p in kept if abs(p["world_original_aligned"][1]-p["world_original_aligned"][2]) == gap]
        if sub:
            by_gap[str(gap)] = dict(n=len(sub), summary=summarize(sub))
    inputs = MANIFEST["bundles"]["learning-panels.zip"]["members"]
    return dict(schema="rf.clock.phase.v1", policy="coupled", seed=8011, update=512,
                sha256={k: inputs[k][1] for k in ("sensitivity_v1.npz", "sensitivity_sync.npz")},
                scope="Isolated swap reward shifts only. Independent virtual blocks from one frozen checkpoint.",
                fields_squared=list(FIELDS), all_pairs=len(edges), eligible=len(kept), edge_exclusions=dropped,
                distinct_blocks=len(cache), summary=summarize(kept), by_gap=by_gap, pairs=kept,
                fixed_summary=summarize(controls), fixed_pairs=controls)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--save", action="store_true")
    args = p.parse_args()
    run = analyze()
    if args.save:
        with FILE.open("x", encoding="utf8", newline="\n") as stream:
            json.dump(run, stream, allow_nan=False, separators=(",", ":"))
            stream.write("\n")
    else:
        from replay import compare
        compare(run, json.loads(FILE.read_bytes()))
    print(json.dumps({k: run[k] for k in ("eligible", "summary", "by_gap")}, indent=1))
