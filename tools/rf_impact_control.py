"""Change only the solver in the pinned eight-policy control cross-check."""
import inspect
import os
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"scripts"),str(ROOT/"tools")]
from tools import rf_fuse_control as baseline
from robofidelity import deep21


def run(root,mode):
    baseline.check(mode in ("deep","relay"),"mode")
    for n in range(512,4097,512):
        rec=baseline.load(root/"results"/f"core-{n}.json")
        baseline.check(rec["summary"][mode]["admissible"] and not rec["errors"] and
                       rec["variants"]==baseline.digest(deep21.__file__),"unqualified kernel")
    body=inspect.getsource(baseline.run)
    baseline.check(body.count("mvjt")==3 and body.count("results/control.json")==1,"adapter")
    body=body.replace("mvjt",mode).replace("results/control.json",f"results/control-{mode}.json")
    body=body.replace("rf.fuse.frozen_control.1","rf.impact.frozen.1")
    scope=dict(vars(baseline),fuse_line=deep21,__file__=__file__)
    exec(compile(body,__file__,"exec"),scope)
    scope["run"](root)


if __name__=="__main__":
    baseline.check(__debug__ and os.getenv("CODEX_HOOK")=="0" and not os.getenv("W61_SLOTS"),"scope")
    run(Path(sys.argv[1]),sys.argv[2])
