"""Localize arithmetic drift before permitting any trajectory-level timing claims."""
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from tools.rf_speed_trace import init, fit, gpu, Plant, bank, cold, wp, t, save, digest, mw
from robofidelity import tail20


def probe(root, label):
    base, cfg = init()
    n = 1024
    result = dict(source=digest(__file__), solver=digest(tail20.__file__), trials={})
    inputs = bank(n, 330221, 3)
    keys = ("qpos", "qvel", "qacc", "solver_niter", "qfrc_constraint", "overflow")
    for kind in ["fixed", *tail20.TARGETS.values(), "all"]:
        selected = {k:v for k,v in tail20.TARGETS.items() if kind in ("all", v)}
        with patch.object(tail20, "TARGETS", selected), fit.physics(gpu, base, "fixed"), \
                tail20.install("fixed" if kind == "fixed" else "pack128", isolate=True):
            sim = Plant(n, cfg)
            with wp.ScopedCapture() as step:
                mw.step(sim.model, sim.data)
        cold(sim, inputs)
        traces = []
        for _ in range(10):
            wp.capture_launch(step.graph)
            traces.append({k:wp.to_torch(getattr(sim.data, k)).clone() for k in keys})
        if kind == "fixed":
            reference = traces
        rows = []
        for a, b in zip(reference, traces, strict=True):
            rows.append({k:[int((a[k]!=b[k]).reshape(n,-1).any(1).sum()),
                            float((a[k].double()-b[k].double()).abs().max())] for k in keys})
        result["trials"][kind] = rows
        print(kind, rows[0], rows[-1], flush=True)
    save(root / "results" / (label + ".json"), result)


if __name__ == "__main__":
    probe(Path(sys.argv[1]), sys.argv[2])
