"""Run the frozen independent 9,216-case cross-check, changing only the solver."""
import inspect
import os
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"scripts"),str(ROOT/"tools")]
from tools import rf_fuse_control as frozen
from robofidelity import rounded21


def run(root):
    source=inspect.getsource(frozen.run)
    frozen.check(source.count("mvjt")==3,"replay adapter drift")
    source=source.replace("mvjt","roundjt").replace("rf.fuse.frozen_control.1","rf.cost.frozen_control.1")
    scope=dict(vars(frozen),fuse_line=rounded21,__file__=__file__)
    exec(compile(source,__file__,"exec"),scope)
    scope["run"](root)


if __name__=="__main__":
    frozen.check(os.environ.get("CODEX_HOOK")=="0" and not os.getenv("W61_SLOTS") and __debug__,"scope")
    run(Path(sys.argv[1]))
