"""Pair reward timestamps on the original H trajectory. No retiming in PPO."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "data/event_clock.json"
RHO = .99 * .95


def ordered_pairs(left, right, radius):
    """Match the earliest available event in the same direction and moving segment."""
    i = j = 0
    while i < len(left) and j < len(right):
        if left[i] < right[j] - radius:
            i += 1
        elif right[j] < left[i] - radius:
            j += 1
        else:
            yield int(left[i]), int(right[j])
            i += 1
            j += 1


def gae_squared_per_world(delta):
    """Time-summed squared error. No termination on these 32-action blocks."""
    if len(delta) % 32:
        raise ValueError("expected complete blocks")
    value = 0.
    for i in range(len(delta) - 1, -1, -1):
        if i % 32 == 31:
            acc = 0.
        acc = delta[i] + RHO * acc
        value += acc ** 2
    return value


def audit():
    import numpy as np
    from assets import verify_installed

    verify_installed("learning-panels.zip")
    with (np.load(ROOT/"assets/panels/sensitivity_v1.npz", allow_pickle=False) as a,
          np.load(ROOT/"assets/panels/sensitivity_sync.npz", allow_pickle=False) as b):
        for k in ("Hq", "Hv", "obs", "raw", "old", "Hboot", "Hlk", "ids", "plan", "stop"):
            np.testing.assert_array_equal(a[k], b[k])
        if a["Hterm"].any() or b["Hterm"].any():
            raise ValueError("unexpected terminal transition")
        stop = a["stop"][:, 16:]
        world = a["ids"][16:]
        events = []
        for z in (a, b):
            # A recorded exchange always switches to the opposite of last_sign.
            switch = z["Hsw"][:, 16:].astype(bool)
            signed = -z["last_sign"][:, 16:] * switch
            np.testing.assert_array_equal(abs(signed), switch)
            if (switch & stop).any():
                raise ValueError("exchange during stop")
            events.append(signed)
        u, v = events
        delta = 1.6 * (abs(u) - abs(v))
        np.testing.assert_allclose(a["Hr"][:, 16:] - b["Hr"][:, 16:], delta, atol=2e-7, rtol=0)
    segments = stop.cumsum(axis=0)
    counts = []
    for radius in range(4):
        pairs = []
        for w in range(len(world)):
            for sign in (-1, 1):
                for segment in np.unique(segments[~stop[:, w], w]):
                    mask = segments[:, w] == segment
                    left, right = [np.flatnonzero(mask & (x[:, w] == sign)) for x in events]
                    pairs.extend((w, i, j) for i, j in ordered_pairs(left, right, radius))
        counts.append(len(pairs))
    removed = delta.copy()
    crossing = []
    for w, i, j in pairs:
        if i // 32 != j // 32:
            if not (delta[i, w] == 1.6 and delta[j, w] == -1.6):
                raise ValueError("overlapping clock differences")
            removed[[i, j], w] = 0.
            crossing.append(dict(world=int(world[w]), original=i, aligned=j))
    within = 1 + (1-RHO)**2 * sum(RHO**(2*j) for j in range(31))
    across = 1 + sum(RHO**(2*j) for j in range(32))
    return dict(seed=8011, policy="coupled", prefix="H", held_out_actions=int(delta.size),
                original=int(abs(u).sum()), aligned=int(abs(v).sum()), differing=int((delta != 0).sum()),
                matched_by_radius_0_to_3=counts, cross_block_at_radius_3=crossing,
                gae_squared=float(gae_squared_per_world(delta).sum()),
                gae_squared_without_crossing_pairs=float(gae_squared_per_world(removed).sum()),
                one_tick_within_max_per_reward_squared=within, one_tick_across_per_reward_squared=across,
                scope="Post hoc one-to-one matches, zero-based times. No physical event identity or gradient claim.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--save", action="store_true")
    options.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = audit()
    if args.check:
        from replay import compare
        compare(result, json.loads(OUTPUT.read_bytes()))
    payload = json.dumps(result, indent=2, allow_nan=False)
    if args.save:
        with OUTPUT.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(payload + "\n")
    print(payload)
