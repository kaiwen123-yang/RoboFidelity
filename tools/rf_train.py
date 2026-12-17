"""Run one independent Go2 training ablation per process.

CODEX_HOOK=0 python -B -u tools/rf_train.py --output local/rf01/stock-8013-1 \
    --solver stock --seed 8013 --updates 12 --probe

Use another output path and a fresh process for every replicate. The optional
diagnostic NPZ captures update one and affects wall time. Do not use probed
trials as speed benchmarks. --check-inputs is offline and needs no GPU.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from robofidelity.rf_train import ARMS, SOLVERS, inputs, learner_source, run


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", type=Path, default=Path(os.getenv("RF_FIXTURE_ROOT", ROOT / "assets/go2")))
    p.add_argument("--output", type=Path)
    p.add_argument("--solver", choices=SOLVERS, default="stock")
    p.add_argument("--arm", choices=ARMS, default="coupled")
    p.add_argument("--seed", type=int, default=8013)
    p.add_argument("--updates", type=int, default=12)
    p.add_argument("--probe", action="store_true")
    p.add_argument("--check-inputs", action="store_true")
    args = p.parse_args()
    if not args.check_inputs and args.output is None:
        p.error("Specify a fresh --output directory")
    if not (0 <= args.seed < 2**31 and 1 <= args.updates <= 512):
        p.error("Expected a nonnegative 31-bit seed and 1–512 updates")
    args.assets = args.assets.resolve()
    cfg, provenance = inputs(args.assets)
    for probe in (True, False):
        compile(learner_source(probe), "<rf-independent-ppo>", "exec")
    if args.check_inputs:
        print(json.dumps(provenance, indent=2))
        return
    args.output.mkdir(parents=True, exist_ok=False)
    try:
        run(args, cfg, provenance)
    except BaseException:
        (args.output / "failure.txt").write_text(traceback.format_exc(), encoding="utf8")
        raise


if __name__ == "__main__":
    main()
