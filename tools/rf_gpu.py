"""Fixed-step Go2 GPU tolerance audit, isolated from the PPO and historical queues.

Use the 4.2.0 core and MJWarp wheels, Warp 1.20.0, and both verified bundles.
Each branch starts cold from the same real q/v samples and action targets.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NAMES = ("tight", "base", "mid", "loose", "mix", "mix_alt", "loose_ls", "stress")
FIELDS = ("qpos", "qvel", "qacc_warmstart", "qfrc_constraint", "nefc", "solver_niter", "overflow")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def options(n):
    rng = np.random.default_rng(17122026)
    ids = rng.permutation(n)
    for key, tol in zip(NAMES, (1e-10, 1e-8, 1e-7, 1e-6, 1e-6, 1e-6, 1e-6, 1e-4), strict=True):
        arr = np.full(n, tol, dtype="f4")
        if key == "mix":
            arr[ids[:n//4]] = 1e-8
        if key == "mix_alt":
            arr[ids[n//4:n//2]] = 1e-8
        yield key, (arr, np.full(n, 1e-4 if key == "loose_ls" else .01, dtype="f4"))


def samples(n, native, base, trajectory):
    archive = ROOT / "assets/panels/sensitivity_sync.npz"
    rng = np.random.default_rng(732621)
    ids = rng.permutation(319 * 32)[:n]
    t, j = ids // 32, ids % 32
    with np.load(archive, allow_pickle=False) as z, np.load(base / trajectory) as tr:
        q, v = z["Hq"][t, j], z["Hv"][t, j]
        home = tr["control"][0, 8:20].astype("f4")
        ctrl = home + np.tanh(z["raw"][t+1, j]) * np.array([.18,.32,.4]*4, dtype="f4")
        ctrl[:, ::3] += z["plan"][j, 6, None]
        np.clip(ctrl, *native.actuator_ctrlrange.T, out=ctrl)
        f = np.zeros((n, native.nbody, 6), dtype="f4")
        f[:, native.body("trunk").id, 2] = -z["plan"][j, 5]
    return dict(qpos=q, qvel=v, ctrl=ctrl, xfrc_applied=f)


def running():
    cmd = ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"]
    pids = {int(pid) for pid in subprocess.check_output(cmd, text=True).split() if pid.isdigit()}
    return len(pids - {os.getpid()})


def run(n, flag, blocks):
    import warp as wp
    import mujoco as mj
    import mujoco_warp as mw
    from mujoco_warp._src import solver
    from p08 import v3_solver_test as fx
    if (mj.__version__, mw.__version__, wp.__version__) != ("4.2.0", "4.2.0", "1.20.0"):
        raise ValueError("require pinned stack")
    wp.config.kernel_cache_dir = os.environ["WARP_CACHE_PATH"]
    wp.config.log_level = wp.LOG_WARNING
    wp.init()
    wp.set_device("cuda:0")
    base = ROOT / "assets/go2"
    native, _ = fx.fixture_data(base, mj)
    x = samples(n, native, base, fx.TRAJECTORY)
    m = mw.put_model(native)
    m.opt.deterministic = mw.DeterminismType(flag)
    d = mw.make_data(native, nworld=n, nconmax=32, njmax=160)
    settings = dict(options(n))
    m.opt.tolerance, m.opt.ls_tolerance = [wp.array(a, dtype=wp.float32) for a in settings["base"]]
    if m.is_sparse or m.nv != 18 or m.opt.tolerance.shape != (n,):
        raise ValueError("expected vectorized dense Newton")

    def reset(key):
        arr, line = settings[key]
        mw.reset_data(m, d)
        m.opt.tolerance.assign(arr)
        m.opt.ls_tolerance.assign(line)
        for name, values in x.items():
            getattr(d, name).assign(values)
        wp.synchronize()

    reset("base")
    for _ in range(2):
        mw.step(m, d)
    wp.synchronize()
    with patch.object(solver, "_solve_onchip", wraps=solver._solve_onchip) as calls:
        with wp.ScopedCapture() as cap:
            for _ in range(10):
                mw.step(m, d)
        captured = calls.call_count
    print("captured", n, flag, "onchip entries", captured, flush=True)

    def observe():
        data = {k: getattr(d, k).numpy().copy().reshape(n, -1) for k in FIELDS}
        if not all(np.isfinite(v).all() for v in data.values()):
            raise ValueError("nonfinite")
        return data

    traces, info = {}, {}
    for key in (*NAMES, "base_repeat"):
        setting = "base" if key == "base_repeat" else key
        reset(setting)
        np.testing.assert_array_equal(m.opt.tolerance.numpy(), settings[setting][0])
        np.testing.assert_array_equal(m.opt.ls_tolerance.numpy(), settings[setting][1])
        if d.qacc_warmstart.numpy().any():
            raise ValueError("warmstart not reset")
        values = []
        for _ in range(10):
            wp.capture_launch(cap.graph)
            values.append(observe())
        a = {k: np.stack([v[k] for v in values]) for k in FIELDS}
        traces[key] = a
        warnings, freq = np.unique(a["overflow"], return_counts=True)
        it, counts = np.unique(a["solver_niter"], return_counts=True)
        info[key] = dict(trace=fx.digest(a), final=fx.digest(values[-1]),
                         warnings=dict(zip(map(str, warnings), map(int, freq))),
                         niter_hist=dict(zip(map(str, it), map(int, counts))),
                         niter_mean=float(a["solver_niter"].mean()), niter_max=int(it.max()),
                         nefc_max=int(a["nefc"].max()))
        if np.any(a["overflow"] & ~np.int64(1024)):
            raise ValueError(f"unexpected overflow {info[key]}")
    def compare(test, ref, mask):
        metrics = {}
        for k in FIELDS:
            a, b = traces[test][k][:, mask], traces[ref][k][:, mask]
            diff = a.astype("f8") - b.astype("f8")
            unequal = (np.ascontiguousarray(a).view("u1") != np.ascontiguousarray(b).view("u1")).any(-1)
            metrics[k] = [int(unequal.any(0).sum()), int(unequal.sum()), float(np.abs(diff).max())]
        return metrics

    for key in info:
        info[key]["vs_base"] = compare(key, "base", slice(None))
        info[key]["vs_tight"] = compare(key, "tight", slice(None))
        if key.startswith("mix"):
            high = settings[key][0] < 1e-7
            info[key]["high_vs_uniform"] = compare(key, "base", high)
            info[key]["low_vs_uniform"] = compare(key, "loose", ~high)

    def measured(key):
        reset(key)
        start = time.perf_counter_ns()
        for _ in range(10):
            wp.capture_launch(cap.graph)
        wp.synchronize()
        ms = (time.perf_counter_ns() - start) / 1e6
        row = observe()
        if np.any(row["overflow"] & ~np.int64(1024)):
            raise ValueError("overflow in timing")
        return [key, ms, fx.digest(row) == info[key]["final"]]

    for name in NAMES:
        measured(name)
    rows = []
    for i in range(blocks):
        if running():
            raise RuntimeError("another GPU user present in timing block")
        # Balanced Williams square. Each ordered pair of neighbors occurs once.
        seq = [NAMES[(i+j) % 8] for j in (0, 1, 7, 2, 6, 3, 5, 4)]
        rows.append([measured(k) for k in seq])
        if running():
            raise RuntimeError("another GPU user present after timing block")
    by_key = [{k: ms for k,ms,_ in row} for row in rows]
    timings = {k: dict(median_ms=statistics.median(row[k] for row in by_key),
                       median_saving_pct=statistics.median(100*(1-row[k]/row["base"]) for row in by_key),
                       faster_blocks=sum(row[k] < row["base"] for row in by_key)) for k in NAMES} if rows else {}
    return dict(schema="rf.gpu.v1", n=n, solver_hash=sha(solver.__file__), source=sha(__file__),
                gpu=wp.get_device().name, python=sys.version.split()[0], numpy=np.__version__,
                mj=mj.__version__, mjwarp=mw.__version__, warp=wp.__version__, input_digest=fx.digest(x),
                xml=fx.XML_SHA, panel=sha(ROOT/"assets/panels/sensitivity_sync.npz"),
                deterministic=flag, onchip_calls_at_capture=captured, nconmax=32, njmax=160,
                vectors={k: fx.digest(dict(tol=a, ls=b)) for k,(a,b) in settings.items()},
                scope="One cold 20ms action per q/v snapshot, 10 launches of 10 steps. Samples every 2ms. "
                      "Timing excludes reset, option upload, construction and diagnostics. No PPO.",
                diff=["worlds_bitwise", "sampled_world_ticks_bitwise", "max_abs"], checks=info,
                block_columns=["name","ms","endpoint_matches_diagnostic"], blocks=rows, timings=timings)


if __name__ == "__main__":
    from assets import verify_installed
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--worlds", type=int, choices=(512, 2048, 4096), default=512)
    p.add_argument("--flag", type=int, choices=(0, 2, 3, 7), default=2)
    p.add_argument("--blocks", type=int, default=8)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.blocks < 0 or args.blocks % 8 or args.out.exists():
        p.error("need a fresh result path and complete 8-block sets")
    sys.path.insert(0, str(ROOT / "scripts"))
    for package in ("go2-inputs.zip", "learning-panels.zip"):
        verify_installed(package)
    result = run(args.worlds, args.flag, args.blocks)
    with args.out.open("x", encoding="utf8") as stream:
        json.dump(result, stream, indent=1, allow_nan=False)
        stream.write("\n")
    print(result["timings"], flush=True)
