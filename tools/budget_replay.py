"""Check whether another learner changes the target's precision allocation.

No GPU, solver or learning. Replays the paired CPU panels. Outputs are
counterfactual selections, not new rollouts. Compare unnormalised TD scores.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys

from assets import ROOT, verify_installed

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
sys.path.insert(0, str(ROOT))
import numpy as np
import torch

from robofidelity.risk import TDRisk, features
from robofidelity.scheduler import PolicyBudget, Scheduler


def scores(name):
    with np.load(ROOT / "assets" / "panels" / name, allow_pickle=False) as archive:
        z = {k: torch.from_numpy(archive[k]) for k in archive.files}
    if z["Lterm"].any() or z["Hterm"].any():
        raise ValueError("this historical probe requires no terminal transitions")
    x = features(z)
    # Separate before computing any calibration outcome.
    def dev_delta(arm):
        return z[arm+"r"][:, :16] + .99*z[arm+"boot"][:, :16] - z["old"][:, :16]
    risk = TDRisk(x[:, :16], dev_delta("L") - dev_delta("H"))
    return risk.predict(x[:, 16:]).tolist(), (z["Lsw"][:, 16:] != z["Hsw"][:, 16:]).tolist()


def run():
    verify_installed("learning-panels.zip")
    torch.set_num_threads(1)
    inputs = [scores(f"sensitivity_{key}.npz") for key in ("sync", "check")]
    a, b = inputs[0][0], inputs[1][0]
    assert len(a) == len(b) == 320
    group = Scheduler([PolicyBudget(k, "Go2", 16, 4) for k in ("coupled", "peak")])
    solo = Scheduler([PolicyBudget("coupled", "Go2", 16, 4)])
    global_diff = 0
    private_diff = shifted_diff = paired_private_diff = 0
    global_swaps = [0, 0]
    shifted_count = 0
    flips = [0, 0]
    allocation = []
    seat_trace = []
    for i, (left, right) in enumerate(zip(a, b), 1):
        x = [("coupled", j, v) for j, v in enumerate(left)]
        y = [("peak", j, v) for j, v in enumerate(right)]
        def solve(batch):
            return [(key, batch.precision) for key in reversed(batch.keys)]
        baseline = solo.step(x, solve)["coupled"]
        # Permute whole peer updates, retaining the same peer distribution and
        # within-update phase. This is a selection test, not a live rollout.
        alternate = [("peak", j, v) for j, v in enumerate(b[(i-1+32) % len(b)])]
        alt_fine = {wid for batch in group.plan(x + alternate)
                    if batch.precision == "fine" for pid, wid in batch.keys if pid == "coupled"}
        out = group.step(reversed(x + y), solve, max_batch_size=(1, 7, 32)[i % 3])
        private_diff += int(out["coupled"] != baseline)
        assert out["coupled"] == baseline
        selected = set()
        for index, key in enumerate(("coupled", "peak")):
            fine = {j for j, item in enumerate(out[key]) if item.value == "fine"}
            assert len(fine) == 4
            if index == 0:
                selected = fine
            flips[index] += sum(flip for j, flip in enumerate(inputs[index][1][i - 1]) if j not in fine)
        global_top = sorted(x + y, key=lambda row: (-row[2], row[0], row[1]))[:8]
        contested = {j for pid, j, _ in global_top if pid == "coupled"}
        shifted = sorted(x + alternate, key=lambda row: (-row[2], row[0], row[1]))[:8]
        shifted_target = {j for pid, j, _ in shifted if pid == "coupled"}
        shifted_diff += int(shifted_target != contested)
        shifted_count += len(shifted_target ^ contested)
        paired_private_diff += int(selected != alt_fine)
        for index, key in enumerate(("coupled", "peak")):
            keep = {j for pid, j, _ in global_top if pid == key}
            global_swaps[index] += sum(flip for j, flip in enumerate(inputs[index][1][i-1]) if j not in keep)
        global_diff += int(contested != selected)
        allocation.append(len(contested))
        seat_trace.append(sorted(selected))
        if i % 32 == 0:
            for current in (group, solo):
                current.commit_update()
            group = Scheduler.resume(reversed(list(group.checkpoints().values())))
    return dict(steps=len(a), worlds_per_policy=16, private_quota=4, global_quota=8,
                policies=["8011 coupled", "8011 peak"], shared_model="Go2",
                private_identity_disagreements=private_diff, global_target_set_changes=global_diff,
                peer_rotation_steps=32, paired_global_changes=shifted_diff,
                paired_global_tier_flips=shifted_count, paired_private_changes=paired_private_diff,
                global_missed_swap_events=global_swaps,
                global_target_slot_histogram={str(n): allocation.count(n) for n in range(9)},
                missed_swap_events=flips, budget_metadata_restores=group.completed_updates,
                target_choices_sha256=hashlib.sha256(json.dumps(seat_trace,separators=(',',':')).encode()).hexdigest(),
                scope="Conditional on precomputed scores. Equal total quota. No GPU, solver, PPO update or speed claim.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions are required")
    report = run()
    print(json.dumps(report, indent=2))
    if sys.argv[1:] == ["--check"]:
        if report != json.loads((ROOT/"data"/"selection_replay.json").read_bytes()):
            raise ValueError("selection differs from the archived CPU replay")
    elif sys.argv[1:] == ["--save"]:
        with (ROOT/"data"/"selection_replay.json").open("x",encoding="utf-8",newline="\n") as f:
            f.write(json.dumps(report, indent=2)+"\n")
    elif sys.argv[1:]:
        raise ValueError("options: --check or --save")
