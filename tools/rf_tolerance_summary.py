"""Check the ten native CPU panels and pool counts within host and policy only."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.rf_tolerance import TASKS, require, sha, variants

DIR = ROOT/"data"/"rf_tolerance"
FILE = DIR/"summary.json"
MODES = ("coupled", "peak")
HOSTS = {"local": (0,), "d54": (16, 32, 48, 64)}
PROBES = ("swap", "locked", "support", "terminal", "any_event")


def check(row, offset, mode, weights):
    require(row["schema"] == "rf.tolerance.v1" and row["mode"] == mode, "schema or treatment")
    require(row["versions"]["mujoco"] == "4.0.0", "different native simulator")
    require(row["steps_ms"] == [.2, 2, 20] and row["steps"] == 416 and row["worlds"] == 16, "clock")
    require(row["offset"] == offset and row["ids"] == list(range(2*offset, 2*(offset+16), 2)), "indices")
    require(len(row["plans"]) == 16, "missing plan")
    for index, plan in enumerate(row["plans"]):
        require(plan[9] == (1000., 0., 30.)[(offset+index) % 3] and plan[4]+30 < row["steps"], "task")
    require((row["checkpoint_seed"], row["checkpoint_update"]) == (8011, 512), "weights")
    require(row["sha256"]["checkpoint"] == weights[f"review2/{mode}.pt"][1], "checkpoint hash")
    require(row["sha256"]["script"] == sha(ROOT/"tools"/"rf_tolerance.py"), "script hash")
    require(row["sha256"]["fixture"] == sha(ROOT/"studies"/"adaptive"/"collect.py"), "collector hash")
    for field, suffix in (("xml", "/G1-project-go2.xml"), ("initial", "/support/trajectory.npz")):
        require(row["sha256"][field] in [v[1] for k, v in weights.items() if k.endswith(suffix)], field)
    require(row["tolerance_and_ls"] == {k: list(v) for k, v in variants().items()}, "variants")
    require(row["warnings"] == 0 and not any(row["repeat_mismatches"].values()), "repeat failed")
    require(set(row["statistics"]) == set(variants()) | {"mix"}, "arms")
    require(row["statistics"]["repeat"] == row["statistics"]["N8"], "repeat counts")
    n = row["worlds"] * row["steps"]
    for entry in row["statistics"].values():
        hist = entry["histogram"]
        require(sum(hist) == n * 100 and all(v >= 0 for v in hist), "physics steps")
        require(sum(i * v for i, v in enumerate(hist)) == entry["newton"], "niter total")
        require(entry["at_cap"] == sum(hist[100:]), "iteration cap")
    for c in [*row["versus_N12"].values(), *row["controls"].values()]:
        require(sum(c["less_equal_more"]) == n, "action count")
        require(c["any_event"] >= max(c[k] for k in PROBES[:-1]), "invalid event union")
        require(sum(v["events"] for v in c["per_task"].values()) == c["any_event"], "event count")
        require(sum(v["actions"] for v in c["per_task"].values()) == n, "task count")
        require(abs(sum(v["td_sum"] for v in c["per_task"].values())/n
                    - c["abs_mean_p99_max"]["td"][0]) < 1.e-12, "TD total")
    d = row["event_direction_N6_to_N8"]
    require(d["stable"] == n-row["versus_N12"]["N10"]["any_event"], "stable count")
    require(d["mixed_improve"] <= d["improve"] and d["mixed_harm"] <= d["harm"], "mixed count")
    if d["stable"] == n:
        err = {k: v["any_event"] for k, v in row["versus_N12"].items()}
        require(err["N6"]-err["N8"] == d["improve"]-d["harm"], "signed events")
        require(err["N6"]-err["mix"] == d["mixed_improve"]-d["mixed_harm"], "mixed events")


def aggregate(rows):
    first = rows[0]
    require(all(r["versions"] == first["versions"] for r in rows), "mixed versions within host")
    actions = sum(r["steps"] * r["worlds"] for r in rows)
    stats = {}
    for k in first["statistics"]:
        stats[k] = {field: sum(r["statistics"][k][field] for r in rows)
                    for field in ("newton", "neval", "swaps", "locked", "terminal", "at_cap")}
    for s in stats.values():
        for field in ("newton", "neval"):
            s[field+"_change_pct_vs_N8"] = 100*(s[field]/stats["N8"][field] - 1)

    def compare(section, k):
        parts = [r[section][k] for r in rows]
        metrics = {}
        for name in parts[0]["abs_mean_p99_max"]:
            results = [x["abs_mean_p99_max"][name] for x in parts]
            # Each validated panel contains exactly the same number of decisions.
            metrics[name] = [sum(v[0] for v in results)/len(results), max(v[2] for v in results)]
        example = max(parts, key=lambda x: x["abs_mean_p99_max"]["td"][2])["max_td_example"]
        return {**{name: sum(c[name] for c in parts) for name in PROBES},
                "less_equal_more": [sum(c["less_equal_more"][i] for c in parts) for i in range(3)],
                "abs_mean_max": metrics, "max_td_example": example,
                "per_task": {task: {field: sum(x["per_task"][task][field] for x in parts)
                                    for field in ("actions", "events", "td_sum")} for task in TASKS}}

    return dict(versions=first["versions"], offsets=[r["offset"] for r in rows], actions=actions,
                newton_grid_steps_per_arm=actions*100, endpoint_probes_per_arm=actions*10,
                statistics=stats, warnings=sum(r["warnings"] for r in rows),
                repeat_errors=sum(sum(r["repeat_mismatches"].values()) for r in rows),
                event_direction_N6_to_N8={k: sum(r["event_direction_N6_to_N8"][k] for r in rows)
                                          for k in first["event_direction_N6_to_N8"]},
                **{section: {k: compare(section, k) for k in first[section]}
                   for section in ("versus_N12", "controls")})


def summarize():
    weights = json.loads((ROOT/"data"/"bundles.json").read_bytes())["bundles"]["go2-inputs.zip"]["members"]
    source = {}
    result = {"schema": "rf.tolerance.aggregate.v1", "receipts_sha256": source}
    identities = set()
    for host, offsets in HOSTS.items():
        panels = {}
        paths = [DIR/f"{mode}.json" for mode in MODES] if host == "local" else sorted((DIR/host).glob("*.json"))
        for p in paths:
            r = json.loads(p.read_bytes())
            mode, index = r["mode"], r["offset"]
            require(mode in MODES and index in offsets and (mode, index) not in panels, f"unexpected panel {p}")
            check(r, index, mode, weights)
            require(r["sha256"]["inputs"] not in identities, "duplicate input panel")
            identities.add(r["sha256"]["inputs"])
            source[p.relative_to(DIR).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
            panels[mode, index] = r
        require(len(panels) == len(MODES)*len(offsets), f"incomplete {host}")
        for offset in offsets:
            require(panels["coupled", offset]["plans"] == panels["peak", offset]["plans"], "unpaired plans")
        result[host] = {mode: aggregate([panels[mode, i] for i in offsets]) for mode in MODES}
    return result


def check_arrays(folder):
    """Optional, NumPy only. Check arrays against the corresponding receipts."""
    import numpy as np
    sys.path.insert(0, str(ROOT/"scripts"))
    from p08.v3_solver_test import digest
    files = sorted(folder.glob("*.npz"))
    require(files, "no panels found")
    for path in files:
        r = json.loads(path.with_suffix(".json").read_bytes())
        with np.load(path, allow_pickle=False) as archive:
            z = {k: archive[k] for k in archive.files}
        require(digest(z) == r["sha256"]["outputs"], "panel hash")
        require(digest({k: z[k] for k in ("plan", "ids", "noise", "state", "obs", "raw")}) ==
                r["sha256"]["inputs"], "input hash")
        for k, s in r["statistics"].items():
            require(np.bincount(z[k+"count"].ravel()).tolist() == s["histogram"], "iterations")
            require(int(z[k+"neval"].sum()) == s["neval"], "line searches")
            td = z[k+"r"] + .99*z[k+"boot"]*(~z[k+"term"]) - z["old"]
            require(np.array_equal(td, z[k+"td"]), "TD")
        def events(k):
            return np.concatenate([z[k+"lab"][:, :, 4:]] +
                                  [z[k+field][..., None] for field in ("sw", "lk", "term")], axis=2)
        e = {k: (events(k) != events("N12")).any(2) for k in r["versus_N12"]}
        for k, err in e.items():
            require(int(err.sum()) == r["versus_N12"][k]["any_event"], "event count")
        harm = e["N8"] & ~e["N6"] & ~e["N10"]
        require(harm.sum() == r["event_direction_N6_to_N8"]["harm"], "harm count")
        sup = (z["N6sw"] != z["N8sw"])
        require(sup.sum() == r["controls"]["N6_vs_N8"]["swap"], "swap")
        print(path.name, "verified, disputed references / harm / N6-N8 swaps")
        for what, mask in (("N10/N12", e["N10"]), ("N6->N8 harm", harm), ("swap", sup)):
            for t, i in zip(*np.where(mask)):
                print(what, "t", int(t), "id", int(z["ids"][i]), "N6/N8/N10/N12 [swap, reward, TD]",
                      [[float(z[k+field][t, i]) for field in ("sw", "r", "td")]
                       for k in ("N6", "N8", "N10", "N12")])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true", help="create a new summary.json")
    cli.add_argument("--raw-dir", type=Path, help="check optional same-stem NPZ/JSON with NumPy")
    args = cli.parse_args()
    if args.raw_dir:
        check_arrays(args.raw_dir)
        sys.exit(0)
    result = summarize()
    if args.write:
        with FILE.open("x", encoding="utf8", newline="\n") as out:
            json.dump(result, out, ensure_ascii=False, indent=2, allow_nan=False)
            out.write("\n")
    else:
        require(json.loads(FILE.read_bytes()) == result, "stored summary differs")
    for host in HOSTS:
        for mode, r in result[host].items():
            print(host, mode, r["actions"], "positions", r["statistics"]["N6"]["newton_change_pct_vs_N8"],
                  "% N6 vs N8 Newton work", r["event_direction_N6_to_N8"])
