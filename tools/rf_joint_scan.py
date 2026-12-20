"""One serial GPU queue behind the existing confirmation. No calendar limit."""
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from robofidelity import tail20
from tools.rf_world_state import check, load, save, digest

STAGES = [(4096, 18), (512, 10), (2048, 14), (1024, 12)]
SOURCE = ROOT / "tools" / "rf_tail20.py"


def plan():
    return dict(schema="rf.active.scan.1", code=digest(__file__), solver=digest(tail20.__file__),
                test=digest(SOURCE), timing=digest(ROOT / "tools/rf_speed_solver.py"),
                trace=digest(ROOT / "tools/rf_speed_trace.py"), offset=71000, stages=[
                    dict(worlds=n, blocks=b, modes=[m for m in tail20.MODES
                         if not m.startswith("quad") or int(m[4:]) < n])
                    for n,b in STAGES], ranking="4096 paired median, numeric pass all applicable sizes",
                exclude=["fixed", "gate128"], cpu_sync_in_graph=False)


def rank(rows):
    scores = {}
    for k,r in rows[0]["summary"].items():
        if k in ("fixed", "gate128"):
            continue
        ok = all(k not in row["requested"] or row["summary"].get(k,{}).get("admissible",False)
                 for row in rows)
        if ok:
            scores[k] = r["median_saving_pct"]
    compact = {k:v for k,v in scores.items() if k.startswith("quad")}
    return dict(scores=scores, candidate=max(scores,key=scores.get) if scores else None,
                indexed=max(compact,key=compact.get) if compact else None,
                scope="screen only; negative time savings allowed for short PPO diagnosis")


def run(root):
    file = root / "scan.json"
    if not file.exists():
        save(file,plan())
    p = load(file)
    check(p == plan(), "registration drift")
    print("registered",digest(file),flush=True)
    prior = root.parent / "speed20"
    while not (prior/"logs/confirm.rc").exists():
        time.sleep(12)
    check((prior/"logs/confirm.rc").read_text().strip()=="0"
          and len(load(prior/"results/confirmation-complete.json")["paired"]) == 4, "prior queue")
    rows = []
    for i,trial in enumerate(p["stages"]):
        n = trial["worlds"]
        out = root / "results" / f"grid-{n}.json"
        if not out.exists():
            print("starting", n, time.time(), flush=True)
            subprocess.run([sys.executable, "-B", "-u", __file__, str(root), str(i)], check=True)
        r = load(out)
        check(not r["errors"] and r["requested"]==trial["modes"] and r["blocks"]==trial["blocks"]
              and r["width"]==n and r["variants"]==p["solver"] and r["driver"]==p["test"]
              and r["summary"]["fixed"]["admissible"], "invalid comparison")
        rows.append(r)
    result = dict(scan=digest(file), **rank(rows))
    out = root / "results/selection.json"
    if not out.exists():
        save(out, result)
    check(load(out)==result, "selection drift")
    print("selection", result, flush=True)


if __name__ == "__main__":
    base = Path(sys.argv[1])
    check(os.environ.get("CODEX_HOOK")=="0" and __debug__ and not os.environ.get("W61_SLOTS"), "scope")
    if len(sys.argv)==2:
        with (base/"logs/scan.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            run(base)
    else:
        from tools import rf_tail20
        p = load(base/"scan.json")
        check(p==plan(), "sources")
        task = p["stages"][int(sys.argv[2])]
        bank = rf_tail20.test.bank
        size = task["worlds"]
        with patch.object(rf_tail20.test,"bank",lambda n,seed,c:bank(n, seed+p["offset"], c)):
            rf_tail20.run(base, f"grid-{size}", size, task["blocks"], task["modes"])
