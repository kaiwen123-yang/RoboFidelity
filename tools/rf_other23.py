"""Independent new-seed 512-update CPU confirmation of both calibrated robot tasks."""
from pathlib import Path
import os
import sys
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools import rf_cross_challenge as challenge
from tools import rf_cross_train as base
from tools.rf_pool import read,write,check,sha

SEEDS=tuple(range(2317101,2317113))
SCENARIOS=2391201
POINTS=(64,128,256,384,448,512)
ORIGINAL=challenge.plan


def design(root):
    d=ORIGINAL(root)
    d["pins"]["tools/rf_other23.py"]=sha(Path(__file__))
    d["capacity"]["cores"]=d["capacity"]["cpu"]=12
    for task in d["tasks"]:
        task["run"][3]="{repo}/tools/rf_other23.py"
    d["scope"]="CPU-only. Per-robot native 1ms evaluation, zero and frozen initial controls. No GPU credit."
    return d


def execute(root,key=None):
    with patch.multiple(base,SEEDS=SEEDS,ASSESS=SCENARIOS,POINTS=POINTS,TEST_WORLDS=48,UPDATES=512), \
         patch.object(challenge,"ASSESS",SCENARIOS),patch.object(challenge,"plan",design):
        if not key:
            check(not (root/"cpu.json").exists(),"existing plan")
            write(root/"cpu.json",design(root))
        else:
            check(read(root/"cpu.json")==design(root),"plan drift")
            challenge.train(root,key)


if __name__=="__main__":
    check(__debug__ and os.getenv("CODEX_HOOK")=="0" and os.getenv("CUDA_VISIBLE_DEVICES")=="-1","CPU only")
    op,path,*more=sys.argv[1:]
    check(op in ("build","train") and len(more)==int(op=="train"),"mode")
    execute(Path(path).resolve(),*more)
