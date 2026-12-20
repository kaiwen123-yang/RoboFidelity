"""Offline verification using the two already-published E12 records; never starts a replay."""
from pathlib import Path
import hashlib
import json
import sys

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"data/fuse20"
SIGNALS=("ctrl","fz","normalized_actor","qpos","qvel","torque","warning")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bind(x,msg):
    if not x:
        raise ValueError(msg)


def extract(base,trial):
    original=json.loads(base.read_bytes())
    x=json.loads(trial.read_bytes())
    r=x["raw"]
    bind(digest(base)==x["reference"] and original["solver"]=="fixed" and r["solver"]=="mvjt","reference")
    bind(x["source"]==digest(ROOT/"tools/rf_fuse_control.py") and
         x["line"]==digest(ROOT/"robofidelity/fuse_line.py"),"implementation")
    bind(r["training_updates"]==0 and r["update"]==512 and r["physics_steps"]==552960000 and
         r["worlds"]==9216 and r["locked_crosscheck"]==[0,9,18],"panel")
    bind(x["exact"] and not x["differences"] and x["signal_hashes"]==168 and
         original["rows"]==r["rows"],"row or signal divergence")
    seeds=list(range(968101,968109))
    panels=["now","lag30","straight"]
    bind([(a["panel"],a["seed"]) for a in r["rows"]]==[(p,s) for p in panels for s in seeds],"order")
    rows=[]
    for a in r["rows"]:
        bind(sorted(a["hashes"])==list(SIGNALS) and all(len(v)==64 for v in a["hashes"].values()),"hashes")
        rows.append(dict(seed=a["seed"],panel=a["panel"],strict=a["strict"],fall=a["all384"]["fall"],
                         limit=a["all384"]["joint_limit"],warnings=a["all384"]["warnings"],
                         nonfinite=a["all384"]["nonfinite"],
                         row_sha256=hashlib.sha256(json.dumps(a,sort_keys=True,separators=(",",":")).encode()).hexdigest()))
    bind(sum(v["strict"] for v in rows)==x["reference_pass"] and
         sum(v["fall"] for v in rows)==x["reference_falls"],"counts")
    return dict(reference=digest(base),trial=digest(trial),solver=x["line"],runner=x["source"],
                worlds=r["worlds"],signals=list(SIGNALS),hash_matches=x["signal_hashes"],rows=rows,
                description="frozen policies only; same full timestep. No training speed or mixed-control claim.")


if __name__=="__main__":
    directory=Path(sys.argv[1])
    report=extract(directory/"f1-fine-512.json",directory/"control.json")
    path=DATA/"frozen-e12.json"
    if not path.exists():
        with path.open("x",encoding="utf8",newline="\n") as out:
            json.dump(report,out,sort_keys=True,indent=2)
            out.write("\n")
    bind(report==json.loads(path.read_bytes()),"receipt changed")
    print("verified",len(report["rows"]),report["hash_matches"])
