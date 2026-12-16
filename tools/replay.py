"""Replay frozen CPU signal/gradient diagnostics into a NEW temporary folder.
No SSH, accelerator access, optimizer step, physics rollout, or model writes.
"""
from __future__ import annotations
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from assets import ROOT, verify_installed

ADAPTIVE = ROOT / "studies" / "adaptive"


def compare(a, b, path=""):
    if type(a) is not type(b):
        raise ValueError(f"{path}: type mismatch")
    if isinstance(a, dict):
        if a.keys() != b.keys():
            raise ValueError(f"{path}: wrong fields")
        for key in a:
            compare(a[key], b[key], path + "/" + key)
    elif isinstance(a, list):
        if len(a) != len(b):
            raise ValueError(f"{path}: wrong length")
        for i, (x, y) in enumerate(zip(a, b)):
            compare(x, y, path + "/" + str(i))
    elif isinstance(a, float):
        if not math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-10):
            raise ValueError(f"{path}: {a} vs {b}")
    elif a != b:
        raise ValueError(f"{path}: {a} vs {b}")


def replay(out: Path, quick: bool) -> None:
    panels = ROOT / "assets" / "panels"
    import_paths = [str(ROOT/"scripts"), *filter(None, os.getenv("PYTHONPATH", "").split(os.pathsep))]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(import_paths), CUDA_VISIBLE_DEVICES="-1",
               CODEX_HOOK="0", RF_FIXTURE_ROOT=str(ROOT/"assets"/"go2"),
               MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    jobs = [("coupled","analyze.py",["sensitivity_sync.npz","aligned.json"])]
    if not quick:
        jobs += [("coupled","analyze.py",["sensitivity_v1.npz","pilot.json"]),
                 ("peak","analyze.py",["sensitivity_check.npz","peak.json"])]
        for policy in ("coupled","peak"):
            jobs += [(policy,"reference_check.py",["",f"robust_{policy}.json"]),
                     (policy,"virtual_step.py",["",f"virtual_{policy}.json"])]
    for policy, source, (data, result) in jobs:
        cmd = [sys.executable, "-B", str(ADAPTIVE / source), str(panels / data)]
        if data:
            cmd.append(result)
        subprocess.run(cmd, env=dict(env, PROBE_POLICY=policy), cwd=out, check=True)
        compare(json.loads((out/result).read_bytes()), json.loads((ADAPTIVE/result).read_bytes()), result)
        print("Verified",result,flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="Verify only the aligned coupled panel")
    parser.add_argument("--out", type=Path, help="Optional new directory for the generated JSON")
    args=parser.parse_args()
    if not __debug__:
        raise RuntimeError("Use Python without -O")
    if os.name != "posix":
        raise RuntimeError("Use Linux or WSL for the historical Torch dependencies")
    verify_installed("go2-inputs.zip")
    verify_installed("learning-panels.zip")
    if args.out:
        args.out.mkdir(parents=True,exist_ok=False)
        replay(args.out.resolve(),args.quick)
    else:
        with TemporaryDirectory(prefix="rf-replay-") as temp:
            replay(Path(temp),args.quick)
