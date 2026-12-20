"""Replay the eight frozen f1-fine policies on the new line+gradient kernels.

The original fixed E12 file is read-only. This result is never passed off as a
new policy qualification, nor used to select checkpoints.
"""
from contextlib import contextmanager
import os
from pathlib import Path
import sys
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"scripts"),str(ROOT/"tools")]
from tools import rf_behavior_eval as score
from tools.rf_world_state import load,save,digest,check
from robofidelity import fuse_line


def run(root):
    previous=root.parent/"joint20"
    reference=previous/"scores/f1-fine-512.json"
    record=load(previous/"records/f1-fine.json")
    original=load(reference)
    end=load(previous/"done/f1-fine.json")
    ev=score.evaluator
    out=root/"results/control.json"
    check(not out.exists() and digest(ev.__file__)==score.PIN and
          digest(reference)==end["score_files"]["512"] and digest(previous/"records/f1-fine.json")==end["record"],
          "reference binding")
    fixed=score.summarize(original,record,512)
    check(record["seeds"]==list(range(968101,968109)) and record["method"]=="fine","scope")
    source=previous/"run/f1-fine"
    dispatch={}
    old=ev.ev.physics
    @contextmanager
    def physics(*a,**kw):
        with old(*a,**kw) as counts,fuse_line.install("mvjt") as hooks:
            dispatch["variant"]=hooks
            yield counts
    def loader(base,method,u):
        check((base,method,u)==(source,"fine",512),"policy")
        return score.policies(base,record,u)
    def capture(folder,name,data):
        check(folder/name==out and data["worlds"]==9216 and data["training_updates"]==0
              and data["locked_crosscheck"]==[0,9,18] and data["script"]==score.PIN,"control coverage")
        dispatch["data"]=data
    with patch.object(ev,"inputs",loader),patch.object(ev.ev,"physics",physics),patch.object(ev.ev,"save",capture):
        ev.evaluate(source,"fine",512,out,Path("/dev/shm"),(0,9,18))
    replay=dispatch["data"]
    diffs=[]
    comparisons=0
    for a,b in zip(original["rows"],replay["rows"],strict=True):
        check(all(a[k]==b[k] for k in ("actor","checkpoint","seed","panel")),"model changed")
        keys=[k for k in set(a)|set(b) if a.get(k)!=b.get(k)]
        hashes=[k for k,v in a["hashes"].items() if b["hashes"].get(k)!=v]
        comparisons+=len(a["hashes"])
        if keys:diffs.append(dict(seed=a["seed"],panel=a["panel"],fields=sorted(keys),hashes=sorted(hashes)))
    check(comparisons==168,"signal coverage")
    replay["solver"]="mvjt"
    replay["schema"]="rf.fuse.frozen_control.1"
    save(out,dict(source=digest(__file__),line=digest(fuse_line.__file__),reference=digest(reference),
         dispatch=dispatch["variant"],exact=not diffs,differences=diffs,raw=replay,signal_hashes=comparisons,
         reference_pass=sum(v["passed"] for v in fixed.values()),reference_falls=sum(v["fall"] for v in fixed.values()),
         scope="same frozen full-precision policies, changed execution only, shared GPU"))
    print("mvjt control",comparisons,"hashes; differing rows",len(diffs),flush=True)
    check(not diffs,"frozen policy divergence")


if __name__=="__main__":
    check(os.environ.get("CODEX_HOOK")=="0" and not os.getenv("W61_SLOTS") and __debug__,"scope")
    run(Path(sys.argv[1]))
