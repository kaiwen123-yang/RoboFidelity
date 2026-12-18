"""D54 stage-sensitivity driver. Reuse the locked trainer without editing it."""
from __future__ import annotations

import argparse
import inspect
import json
import os
from pathlib import Path
import sys
import time
import traceback
from types import FunctionType

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools"),str(ROOT/"scripts")]
from robofidelity import stages as policy, six
from robofidelity.rf_train import require, sha
from tools import rf_six_train as old

OLD_SHA="e2fd716ebdf50aded9c1903f716cb066c7c689c62de0f3e30e9304a9dda56982"
RISK_SHA="04e04586a1defc4d70e3a35a828a48437c62bca0ed1cd3a491ca35f9403ac0c6"


def adapt(source):
    template=old.adapt(source)
    require(template.count("RoboFidelity-six-v1")==1,"identity")
    return template.replace("RoboFidelity-six-v1","RoboFidelity-stages-v1")


def build():
    require(sha(old.__file__)==OLD_SHA and sha(six.__file__)==RISK_SHA,"baseline changed")
    # Only replace bindings for scheduler, source, clock checks and run identity.
    # Rollout, observation, random draws, PPO, and checkpoint serialization stay intact.
    src=inspect.getsource(old.device_job)
    rules=[
        ('arm=="learning"','arm=="adaptive"'),
        ('schedule.fine==u*six.quota(arm)','len(schedule.blocks[-1]["fine"])==schedule.blocks[-1]["quota"]'),
        ('1,32,160,320,352,16384','1,32,160,320,352,4096,4097,8192,8193,12288,12289,16384'),
        ('rf.six.v1','rf.stages.v1'),
        ('info.update(source=sha(__file__),','info.update(source=sha(__file__),parent=OLD_SHA,signal=RISK_SHA,'),
    ]
    for key,replacement in rules:
        require(src.count(key)==1,"trainer drift: "+key)
        src=src.replace(key,replacement)
    make=FunctionType(old.make_lane.__code__,dict(vars(old),adapt=adapt))
    ctx=dict(vars(old),six=policy,__file__=__file__,OLD_SHA=OLD_SHA,RISK_SHA=RISK_SHA,make_lane=make)
    exec(compile(src,"<rf-stage-train>","exec"),ctx)
    return ctx["device_job"]


def main():
    start=time.perf_counter()
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm",required=True,choices=policy.ORDER)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--updates",type=int,choices=(1,2,8,12,512),default=512)
    args=parser.parse_args()
    args.seeds=policy.SEEDS
    args.cohort=0
    require(__debug__ and os.getenv("CODEX_HOOK")=="0" and not os.getenv("W61_SLOTS"),"independent run")
    driver=build()
    args.out.mkdir(exist_ok=False,parents=True)
    try:
        driver(args,start)
    except BaseException:
        (args.out/"failure.txt").write_text(traceback.format_exc(),encoding="utf-8")
        raise


if __name__=="__main__":
    main()
