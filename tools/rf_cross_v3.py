"""Same coupled policy and full fixed physics as rf_six_train. Only the number of independent lanes varies."""
from pathlib import Path
from types import SimpleNamespace
import os
import time
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"scripts"),str(ROOT/"tools")]
from tools import rf_six_train


def job(out,updates,seeds):
    if len(seeds) not in (1,8,12,24) or updates not in (2,12) or len(set(seeds))!=len(seeds):
        raise ValueError("unregistered development width or workload")
    if not __debug__ or os.getenv("CODEX_HOOK")!="0" or os.getenv("W61_SLOTS"):
        raise ValueError("isolated sim")
    out.mkdir(parents=True)
    rf_six_train.device_job(SimpleNamespace(arm="high",seeds=seeds,updates=updates,cohort=0,out=out),time.perf_counter())


if __name__=="__main__":
    job(Path(sys.argv[1]),int(sys.argv[2]),list(map(int,sys.argv[3:])))
