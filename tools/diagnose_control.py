"""Recompute restart diagnostics and prepare two unexecuted cross-evaluation inputs.

Offline only. Uses recorded scoring rows, never loads weights or contacts a host.
"""
import argparse
from datetime import datetime
import json
from statistics import median

from control_results import BASE, OUT, ARMS, PAIRS, check_training, read_cases, read, paired

ROOT = OUT.parents[1]
HISTORY = ROOT / "results/terrain_memory/p08"
OUTPUT = BASE / "restart_diagnostic.json"


def describe(data, ids):
    return dict(n=len(ids), speed=sum(data[i]["speed"] for i in ids),
                switch=sum(data[i]["post_switch_count"] > 0 for i in ids),
                neither=sum(not data[i]["speed"] and data[i]["post_switch_count"] == 0 for i in ids),
                median={k:median(data[i][k] for i in ids) for k in
                        ("post_position_m", "post_switch_count", "post_work_J", "post_target_m")})


def diagnose():
    checks, hist, _ = check_training()
    old, om = read_cases("historical")
    new, nm = read_cases("shared")
    durations = []
    for a, p in PAIRS:
        result = read(OUT / f"panel-{a}-{p}.json")
        durations.append(int((datetime.fromisoformat(result["at"]) -
                              datetime.fromisoformat(result["started"])).total_seconds()))
    hashes = {a:dict(original=hist[a]["actor_hash"],
                     ordered_independent=checks["reference"][a]["actor_hash"],
                     ordered_four=checks["A"][a]["actor_hash"],
                     ordered_twenty_four=checks["F"][a]["actor_hash"]) for a in ARMS}
    # The strongest observed decline among the two stop-and-switch treatments.
    arm, panel = "coupled", "straight"
    key = arm + "-" + panel
    ids = [(arm, panel, i) for i in range(64, 384)]
    matrix = om[key]["matrix"]
    assert matrix == nm[key]["matrix"]
    comp = paired([old[i] for i in ids], [new[i] for i in ids])
    lost = [i for i in ids if old[i]["exchange_joint"] > new[i]["exchange_joint"]]
    gained = [i for i in ids if old[i]["exchange_joint"] < new[i]["exchange_joint"]]
    assert len(lost) == comp["lost"] and len(gained) == comp["gained"]
    assert comp["old_full"] == comp["new_full"] == 320
    focus = dict(n=320, old=describe(old, ids), new=describe(new, ids),
                 lost_worlds=[i[2] for i in lost], gained_worlds=[i[2] for i in gained],
                 lost_old=describe(old, lost), lost_new=describe(new, lost),
                 lost_with_less_progress=sum(new[i]["post_position_m"] < old[i]["post_position_m"] for i in lost))

    # A different seed on the development machine. This does not fill either missing cell.
    stock = read(HISTORY / "acceleration_v2/closed.json")
    fixed = read(HISTORY / "acceleration_v3/fixed_8011.json")
    assert stock["weights"] == fixed["weights"] and stock["matrix"] == fixed["matrix"]
    probe = {}
    for a in ("coupled", "peak"):
        s, f = stock["models"][a], fixed["models"][a]
        raw, rerun, ordered = s["cases"]["a"]["strict"], s["cases"]["repeat"]["strict"], f["reference"]["strict"]
        assert len(raw) == len(rerun) == len(ordered) == 320
        def flips(x, y):
            return [64+i for i, (b, c) in enumerate(zip(x, y)) if b != c]
        assert len(flips(raw, rerun)) == s["aa"]["strict"]["changed"]
        assert flips(raw, ordered) == f["old_local_strict_disagreements"]["a"]
        assert flips(rerun, ordered) == f["old_local_strict_disagreements"]["repeat"]
        assert sum(ordered) == f["aa"]["strict"]["a"] and f["case_exact"]
        probe[a] = dict(stock_repeat=flips(raw, rerun), stock_to_ordered=flips(raw, ordered),
                        repeat_to_ordered=flips(rerun, ordered), ordered_repeat=f["aa"]["strict"]["changed"])
    ref = checks["reference"][arm]
    asset, = read(OUT / "reference.audit.json")["assets"]
    jobs = [
        dict(train="stock", evaluate="fixed", url=hist[arm]["url"], archive_sha256=hist[arm]["sha256"],
             checkpoint_sha256=hist[arm]["checkpoint"], actor_hash=hist[arm]["actor_hash"]),
        dict(train="fixed", evaluate="stock", url=asset["url"], archive_sha256=asset["sha256"],
             checkpoint_sha256=ref["final_sha"], actor_hash=ref["actor_hash"])
    ]
    return dict(actor_hashes=hashes, paired_straight=focus, development_8011_now=probe,
                historical_panel_s=dict(min=min(durations), median=median(durations), max=max(durations)),
                proposed_only=dict(executed=False, seed=8013, arm=arm, panel=panel, matrix_sha256=matrix,
                                   update=512, worlds=384, primary_cases=320, jobs=jobs))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("--export", action="store_true")
    result = diagnose()
    if parser.parse_args().export:
        OUTPUT.write_bytes((json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n").encode())
    else:
        assert read(OUTPUT) == result
    print("Verified the paired subset and independent historical replay. Cross-evaluations are pending.")
