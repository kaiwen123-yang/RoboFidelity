"""Run in a fresh process. Compare dense Newton with a two-phase CUDA graph."""
import sys
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from tools import rf_speed_solver as test
from robofidelity import tail20


def run(root, label, n, blocks, modes):
    dest = root / "results" / (label + ".json")
    test.check(not dest.exists() and blocks >= 2 and modes[0] == "fixed", "registration")
    with patch.object(test, "variants", tail20):
        r = test.run(root, n, modes, blocks)
    for key, summary in r["summary"].items():
        events = [[(d["falls"], d["limits"], d["warnings"]) for d in p["controls"]]
                  for p in r["checks"][key]]
        reference = [[(d["falls"], d["limits"], d["warnings"]) for d in p["controls"]]
                     for p in r["checks"]["fixed"]]
        valid = events == reference and all(b[key]["warning"] == b["fixed"]["warning"] for b in r["rates"])
        summary["event_match"] = valid
        summary["admissible"] &= valid
    r["driver"] = test.digest(__file__)
    test.save(dest, r)
    test.check(not r["errors"], "capture failed")


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5:])
