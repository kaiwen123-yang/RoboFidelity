"""Correct the final limit count in the pre-screen CPU analysis, retaining the pinned originals."""
import os
from pathlib import Path
import sys
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"scripts"),str(ROOT/"tools")]
from tools import rf_impact_effects as original
from tools.rf_world_state import check,digest,load


def response(group,arm):
    a,b=group["arms"][arm],group["arms"]["minus"]
    check(a["steps"]-b["steps"]==50,"marginal dose")
    check(all(len(x[col])==2 for x in (a,b) for col in ("passed","falls","limits")),"panel vector")
    return tuple(a[k][-1]-b[k][-1] for k in ("passed","falls","limits"))


def run(root):
    version=digest(original.__file__)
    cfg=load(root/"plan.json")
    check(cfg["pins"]["tools/rf_impact_effects.py"]==version and
          cfg["cpu"]==digest(root/"cpu-plan.json"),"original scope")
    old_save=original.save
    def corrected(p,data):
        data.update(original=version,source=digest(__file__),correction="Limit count uses the final panel, as do passes and falls.")
        old_save(p,data)
    with patch.object(original,"response",response),patch.object(original,"save",corrected):
        original.run(root)


if __name__=="__main__":
    check(__debug__ and os.getenv("CODEX_HOOK")=="0" and os.getenv("CUDA_VISIBLE_DEVICES")=="-1","CPU")
    run(Path(sys.argv[1]))
