"""Audit *which way* training exchange bits move when L is replaced by H.

This is a post hoc read of frozen 8011 panels. Only the archived TD baseline
selects worlds. F and Q enter the comparison after selection, never the rank.
No rollout, optimizer, GPU or claim that a finer reference is correct.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "data" / "refinement_replay.json"


def compare(low, high, reference, seats, include=None):
    """All rows have equal width. Apply the original seats before any filtering."""
    initial = higher = both = toward = away = count = 0
    for t, (l, h, r, chosen) in enumerate(zip(low, high, reference, seats, strict=True)):
        keep = include[t] if include is not None else [True] * len(l)
        if len(set(chosen)) != len(chosen) or not set(chosen) <= set(range(len(l))):
            raise ValueError("invalid world IDs")
        for j, (a, b, c, valid) in enumerate(zip(l, h, r, keep, strict=True)):
            if a not in (0, 1) or b not in (0, 1) or c not in (0, 1):
                raise ValueError("expected binary exchange signals")
            if not valid:
                continue
            count += 1
            initial += a != c
            higher += b != c
            both += a != c and b != c
            if j in chosen:
                toward += a != c and b == c
                away += a == c and b != c
    return dict(positions=count, all_low_mismatch=initial, all_high_mismatch=higher,
                both_mismatch=both, selected_toward=toward, selected_away=away,
                mixed_mismatch=initial - toward + away)


def target_seats(left, right):
    # Same global competition and tie break as tools/budget_replay.py.
    ranked = sorted((-risk, policy, j) for policy, row in enumerate((left, right))
                    for j, risk in enumerate(row))
    return {j for _, policy, j in ranked[:8] if policy == 0}


def replay():
    from assets import MANIFEST, verify_installed
    from budget_replay import scores
    import numpy as np
    import torch

    torch.set_num_threads(1)
    package = "learning-panels.zip"
    verify_installed(package)
    original = json.loads((ROOT / "data/selection_replay.json").read_bytes())
    report = dict(seed=8011, update=512, steps=320, held_out_worlds=16, quota=4,
                  step_ms=dict(L=0.4, H=0.2, F=0.1, Q=0.05),
                  scope="One-action branches from H prefixes. Binary training signal only.")
    risks = []
    for policy, tag, levels in (("coupled", "sync", "LHFQ"), ("peak", "check", "LHF")):
        name = f"sensitivity_{tag}.npz"
        risk, _ = scores(name)
        risks.append(risk)
        seats = [sorted(sorted(range(16), key=lambda j: (-row[j], j))[:4]) for row in risk]
        digest = hashlib.sha256(json.dumps(seats, separators=(",", ":")).encode()).hexdigest()
        if policy == "coupled" and digest != original["target_choices_sha256"]:
            raise ValueError("TD selection differs from the archived target")
        with np.load(ROOT / "assets" / "panels" / name, allow_pickle=False) as z:
            if any(z[k+"sw"].shape != (320, 32) or z[k+"term"].any() for k in levels):
                raise ValueError("unexpected panel layout or termination")
            bits = {k: z[k+"sw"][:, 16:].tolist() for k in levels}
        def audit(key, include=None):
            return compare(bits["L"], bits["H"], bits[key], seats, include)
        comparisons = {key: audit(key) for key in levels[1:]}
        if "Q" in levels:
            agree = (np.asarray(bits["Q"]) == np.asarray(bits["F"])).tolist()
            comparisons["Q_where_F_equals_Q"] = audit("Q", agree)
        report[policy] = dict(panel=name, sha256=MANIFEST["bundles"][package]["members"][name][1],
                              choices_sha256=digest, by_reference=comparisons)

    left, right = risks
    # Exhaust the nine non-identity whole-block shifts of this same peer.
    baseline = [target_seats(x, y) for x, y in zip(left, right, strict=True)]
    shifts = {str(shift): sum(target_seats(x, right[(i+shift) % 320]) != baseline[i]
                              for i, x in enumerate(left)) for shift in range(32, 320, 32)}
    if shifts["32"] != original["paired_global_changes"]:
        raise ValueError("peer shift differs from the archived global replay")
    report["global_changed_steps_by_peer_shift"] = shifts
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--save", action="store_true", help="create a new result without overwriting")
    group.add_argument("--check", action="store_true", help="compare all fields with the saved result")
    args = parser.parse_args()
    result = replay()
    payload = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.save:
        with OUTPUT.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(payload)
    if args.check and result != json.loads(OUTPUT.read_bytes()):
        raise ValueError("refinement audit differs from saved evidence")
    print(payload, end="")
