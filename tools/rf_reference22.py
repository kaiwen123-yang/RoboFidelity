"""Read-only Go2 E12 extraction for a fixed 2026-12-22 cut. Run from the D54 evidence root with repo on PYTHONPATH."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys

from tools.rf_six_report import qualify_row,passing

POINTS=tuple(range(64,513,64))
LIMITS={"six":6,"stages18":8,"behave18":41,"balance20":15,"joint20":12}


def read(path):
    return json.loads(path.read_bytes())


def waves(root,source):
    p=root/source
    if source in ("six","stages18"):
        return sorted(f.stem[:-4] for f in (p/"records").glob("*-512.json"))
    if source=="joint20":
        return sorted(f.stem for f in (p/"done").glob("f?-*.json"))
    if source=="balance20":
        return read(p/"design.json")["order"][:LIMITS[source]]
    return [f.stem+"-"+arm for f in sorted((p/"plan").glob("c*.json"))
            for arm in read(f)["arms"]][:LIMITS[source]]


def extract(root,source,name):
    p=root/source
    early=source in ("six","stages18")
    joint=source=="joint20"
    f=(p/"records"/(name+"-512.json") if early else
       p/("done" if joint else "analysis")/(name+".json"))
    reg=read(f)
    train=reg["elapsed_s" if early else "train_s" if joint else "training_s"]
    wall=0.
    reused=[]
    records=defaultdict(list)
    hashes=hashlib.sha256(f.read_bytes())
    actors=hashlib.sha256()
    for u in POINTS:
        scores=p/"scores"/f"{name}-{u}.json"
        alias=None
        if source=="stages18" and not scores.is_file():
            linked=scores.with_suffix(".ref.json")
            alias=read(linked)
            meta=read(p/"scores/finished.json")["batches"][scores.stem]
            assert meta["reused"] and meta["sha256"]==hashlib.sha256(linked.read_bytes()).hexdigest()
            assert alias["update"]==u and alias["method"]==name and alias["parent"] in ("high","low","periodic")
            hashes.update(linked.read_bytes())
            scores=root/"six"/"scores"/f"{alias['parent']}-{u}.json"
            reused.append(u)
        raw=scores.read_bytes()
        hashes.update(raw)
        sha=hashlib.sha256(raw).hexdigest()
        saved=None
        if early:
            clock=read(scores.with_suffix(".time"))
            assert clock["sha256"]==sha and clock["returncode"]==0
            if alias:assert sha==alias["sha256"]
            wall+=clock["wall_s"]
        elif joint:
            assert reg["score_files"][str(u)]==sha
            wall+=reg["eval_s"][str(u)]
            saved=reg["scores"][str(u)]
        else:
            clock=reg["scores"][str(u)]
            assert clock["score"]==sha
            wall+=clock["seconds"]
            saved=clock["rows"]
        groups=defaultdict(dict)
        for r in json.loads(raw)["rows"]:
            qualify_row(r)
            if alias:assert r["actor"]==alias["checkpoints"][str(r["seed"])]["actor"]
            assert r["update"]==u and r["panel"] not in groups[r["seed"]]
            groups[r["seed"]][r["panel"]]=r
        assert len(groups)==8
        for s,z in sorted(groups.items()):
            assert set(z)=={"straight","now","lag30"} and len({r["actor"] for r in z.values()})==1
            actors.update(z["now"]["actor"].encode())
            scores=[z[b]["strict"] for b in ("straight","now","lag30")]
            falls,limits,invalid=[sum(r["all384"][k] for r in z.values()) for k in ("fall","joint_limit","nonfinite")]
            hit=bool(passing(scores,falls) and not limits and not invalid)
            if saved is not None:
                row=saved[str(s)]
                assert (sum(scores),falls,limits,invalid,hit)==tuple(row[k] for k in
                           ("passed","fall","joint_limit","nonfinite","attained"))
            records[s].append([sum(scores),falls,int(hit)])
    assert len(records)==8 and all(len(r)==8 for r in records.values())
    return dict(source=source,name=name,train_s=train,eval_s=wall,records=dict(records),
                reused_eval=reused,actors=actors.hexdigest(),inputs=hashes.hexdigest())


def main():
    if not __debug__:raise ValueError("assertions required")
    root=Path.cwd()
    data=[]
    for src,n in LIMITS.items():
        names=waves(root,src)
        assert len(names)==len(set(names))==n
        for name in names:
            data.append(extract(root,src,name))
        print(src,n,file=sys.stderr,flush=True)
    print(json.dumps(dict(steps=POINTS,columns=["strict_of_960","fall_of_1152","passes_one"],waves=data),
                     separators=(",",":"),sort_keys=True))


if __name__=="__main__":main()
