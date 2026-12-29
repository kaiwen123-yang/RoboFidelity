"""Exclusive, reversible handoff between short pilots in this round. No running job is stopped."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time


def read(path):
    return json.loads(path.read_bytes())


def run(root):
    assert root.name in ("origin29","detail29")
    other=root.parent/"rescue29"
    for d in (root,other):
        h=hashlib.sha256((d/"plan.json").read_bytes()).hexdigest()
        assert h==read(d/"registration.json")["plan"]
    assert read(root/"plan.json")["gpu_after"]==read(other/"plan.json")["gpu_after"]
    jobs=read(other/"registration.json")["jobs"]
    def idle():
        for f in (other/"state").glob("*.json"):
            job=jobs[f.stem]
            if job["kind"] in ("judge","train","outcome"):
                raise RuntimeError("cannot interpose during delivery")
            if read(f)["state"]=="running" and not job.get("cpu"):
                return False
        return True
    idle()
    flag=other/"PAUSE"
    token=root.name+" "+read(root/"registration.json")["plan"]
    with flag.open("x") as f:
        f.write(token)
    try:
        # Observe a completed scheduler pass after reservation, then drain the active pilot.
        started=(other/"status.md").stat().st_mtime_ns
        while (other/"status.md").stat().st_mtime_ns<=started or not idle():
            time.sleep(2)
        # A second pass covers a launch already selected just before the marker appeared.
        first=(other/"status.md").stat().st_mtime_ns
        while (other/"status.md").stat().st_mtime_ns<=first or not idle():
            time.sleep(2)
        print("handoff from short pilot",flush=True)
        subprocess.run([sys.executable,"-B","-u","repo/tools/rf_lanes.py","plan.json","run","--pause","2"],cwd=root,check=True)
        assert read(root/"lanes-complete.json")["plan"]==read(root/"registration.json")["plan"]
    finally:
        if flag.read_text()==token:
            flag.unlink()
            print("returned to rescue29",flush=True)


if __name__=="__main__":
    run(Path.cwd())
