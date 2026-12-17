"""Post-hoc 8011 diagnostic. Reuse the frozen virtual Adam step on CPU only.

Each decision sees the original H history. No policy is trained or stepped.
Run on Linux/WSL with the dependencies and verified inputs in docs/reproduce.md.
"""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / "data/event_budget.json"


def priority(stopped, held, last, loaded):
    """Necessary prefix for the current exchange (2) or stop latch (1)."""
    if stopped:
        return int(held >= 101 - 10)
    possible = ((last == -1 and loaded[0] and loaded[3]) or
                (last == 1 and loaded[1] and loaded[2]))
    return 2 if possible else 0


def select(rows, capacity=4, *, exchange_only=False):
    """Refill four slots per action from zero. Discard credit every 32 actions."""
    if capacity < 4 or (exchange_only and capacity != 4):
        raise ValueError("invalid allowance")
    credit = 0
    chosen = []
    for i, row in enumerate(rows):
        credit = min(capacity, 4 + (credit if i % 32 else 0))
        if exchange_only:
            # Fill exactly four slots even if there are fewer candidates.
            order = sorted(range(len(row)), key=lambda j: (row[j] != 2, j))
        else:
            order = sorted((j for j, p in enumerate(row) if p), key=lambda j: (-row[j], j))
        ids = set(order[:credit])
        chosen.append([j in ids for j in range(len(row))])
        credit -= len(ids)
    return chosen


def replay_policy(policy):
    import numpy as np
    import torch
    from replay import ADAPTIVE, compare

    # This runs in a fresh child and temporary cwd because the historical
    # analysis is a top-level script that writes one JSON and imports by name.
    sys.path[:0] = [str(ADAPTIVE), str(ROOT / "scripts")]
    sys.argv = ["virtual_step.py", str(ROOT / "assets/panels")]
    with redirect_stdout(io.StringIO()):
        env = runpy.run_path(str(ADAPTIVE / "virtual_step.py"))
    saved = Path(f"virtual_{policy}.json")
    compare(json.loads(saved.read_bytes()), json.loads((ADAPTIVE / saved).read_bytes()))
    from p03.e11_signal import TH
    z, td = env["z"], env["td"]
    if env["mode"] != policy or any(z[k+"term"].any() for k in td):
        raise ValueError("unexpected panel identity or terminal event")
    inputs = [z[k].tolist() for k in ("stop", "held", "last_sign")]
    inputs.append((z["hist_min"] >= TH).tolist())
    rows = [[priority(*x) for x in zip(*t, strict=True)] for t in zip(*inputs, strict=True)]
    ranks = torch.tensor(rows)
    for k in td:
        if ((z[k+"sw"].bool() & (ranks != 2)) | (z[k+"lk"] & (ranks != 1))).any():
            raise ValueError(f"prefix excluded a recorded event in {k}")
    result = {}
    for split, subset in (("development", slice(0, 16)), ("held_out", slice(16, 32))):
        part = [r[subset] for r in rows]
        masks = {
            "exchange_fill4": torch.tensor(select(part, exchange_only=True)),
            "both_cap4": torch.tensor(select(part)),
            "both_cap8": torch.tensor(select(part, 8)),
        }
        if split == "held_out":
            masks.update({k: env["masks"][k] for k in ("td", "score", "velocity")})
            masks["coarse"] = torch.zeros_like(masks["td"])
            held_masks = masks
        events = {e: (z["L"+e] != z["H"+e])[:, subset] for e in ("sw", "lk")}
        out = result[split] = dict(differences={k: int(m.sum()) for k, m in events.items()},
                                   candidates=int((ranks[:, subset] != 0).sum()), rules={})
        for name, mask in masks.items():
            counts = mask.sum(1)
            if (counts.reshape(-1, 32).cumsum(1) > 4 * torch.arange(1, 33)).any():
                raise ValueError("spent future allowance")
            out["rules"][name] = dict(used=int(counts.sum()), peak=int(counts.max()),
                missed={k: int((m & ~mask).sum()) for k, m in events.items()})

    # Same first surrogate and single hypothetical Adam step as the archived
    # analysis. Outcomes are read here for scoring, never for prefix selection.
    step, measure = env["step"], env["measure"]
    held_rules = result["held_out"]["rules"]
    refs = ("H", "Q" if policy == "coupled" else "F")
    ref_steps = {r: [step(i, td[r][:, 16:], z[r+"lab"][:, 16:]) for i in range(0, 320, 32)]
                 for r in refs}
    for name, mask in held_masks.items():
        err = torch.where(mask, td["H"][:, 16:], td["L"][:, 16:])
        labels = torch.where(mask[..., None], z["Hlab"][:, 16:], z["Llab"][:, 16:])
        runs = [step(i, err, labels) for i in range(0, 320, 32)]
        for r in refs:
            values = np.array([measure(a, b)[:2] for a, b in zip(runs, ref_steps[r], strict=True)])
            if name in ("td", "score", "velocity"):
                np.testing.assert_allclose(values, [b[r][name][:2] for b in env["blocks"]])
            bits = torch.where(mask, z["Hsw"][:, 16:], z["Lsw"][:, 16:])
            held_rules[name][r] = dict(exchange_mismatch=int((bits != z[r+"sw"][:, 16:]).sum()),
                median_pct=(100 * np.median(values, axis=0)).round(6).tolist(),
                max_pct=(100 * values.max(axis=0)).round(6).tolist(),
                blocks_pct=(100 * values).round(6).tolist())
    return result


def main():
    from assets import verify_installed
    from replay import compare
    parser = argparse.ArgumentParser(description=__doc__)
    opts = parser.add_mutually_exclusive_group()
    opts.add_argument("--save", action="store_true", help="create result once")
    opts.add_argument("--check", action="store_true", help="verify saved result")
    args = parser.parse_args()
    if not __debug__ or os.name != "posix":
        raise RuntimeError("Use Linux or WSL with assertions enabled")
    for bundle in ("learning-panels.zip", "go2-inputs.zip"):
        verify_installed(bundle)
    report = dict(seed=8011, update=512, actions=320, worlds_per_split=16,
                  step_ms=dict(L=0.4, H=0.2, F=0.1, Q=0.05),
                  columns=["relative_actor_gradient_pct", "relative_virtual_actor_step_pct"],
                  scope="Post hoc at H prefixes, ten blocks. No rollout, GPU timing or actual update.")
    for policy in ("coupled", "peak"):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", CODEX_HOOK="0", OMP_NUM_THREADS="1",
                   OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", PROBE_POLICY=policy,
                   RF_FIXTURE_ROOT=str(ROOT / "assets/go2"))
        raw = subprocess.check_output([sys.executable, "-B", str(Path(__file__).resolve()),
                                       "--child"], env=env)
        report[policy] = json.loads(raw)
    if args.check:
        compare(report, json.loads(RESULT.read_bytes()))
    if args.save:
        with RESULT.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    if sys.argv[1:] == ["--child"]:
        policy = os.environ["PROBE_POLICY"]
        if policy not in ("coupled", "peak") or os.environ.get("CUDA_VISIBLE_DEVICES") != "-1":
            raise ValueError("Expected a frozen CPU panel")
        with TemporaryDirectory(prefix="rf-event-") as tmp:
            here = Path.cwd()
            try:
                os.chdir(tmp)
                print(json.dumps(replay_policy(policy), allow_nan=False))
            finally:
                os.chdir(here)
    else:
        main()
