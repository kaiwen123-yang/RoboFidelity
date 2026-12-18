"""Finite local collector. SSH reads, immutable GitHub assets, no training or daily log changes."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
import zipfile

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools")]
from tools import rf_stage_publish as pub
from tools.rf_world_state import check,load,digest
from tools.rf_behavior_audit import POINTS

TAG="rf-behavior-20261218"
CACHE=ROOT/"local"/TAG
BASE=ROOT/"data/behavior"

def upload(path):
    pub.TAG=TAG
    pub.upload(path)


def read(host,root,command,timeout=300):
    check(re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9_.-]+",host) and
          re.fullmatch(r"/[a-zA-Z0-9._/-]+/behave18",root) and ".." not in root,"SSH alias")
    with tempfile.TemporaryFile() as f:
        subprocess.run([*pub.SSH,host,"cd "+root+" && "+command],timeout=timeout,check=True,
            stdout=f,stdin=subprocess.DEVNULL)
        f.seek(0)
        return f.read()


def fetch(host,root,remote,dest,sha=None):
    check(re.fullmatch(r"[a-zA-Z0-9_./-]+",remote) and ".." not in remote and not remote.startswith("/"),"path")
    if not dest.exists():
        raw=read(host,root,"cat "+remote,600)
        if sha:check(pub.hashlib.sha256(raw).hexdigest()==sha,"transfer digest")
        else:json.loads(raw)
        pub.store(dest,raw)
    if sha:check(pub.filehash(dest)==sha,"cached digest")


def archive_names(path,record):
    expected={"complete.json","run.json","blocks.jsonl","masks.bin",*(f"forecast-{u}.json" for u in (128,256,384,448))}
    for seed in record["seeds"]:
        expected.update(f"{seed}/"+k for k in ("start.json","result.json","progress.jsonl"))
        expected.update(f"{seed}/update-{u:06d}.pt" for u in (1,*POINTS))
    names=subprocess.check_output(["tar","-tf",str(path)],text=True,timeout=100).splitlines()
    check(len(names)==104 and set(names)==expected,"unsafe or incomplete model bundle")


def check_probe(z,wave,step,plan):
    prefix=f"shadow/{wave}-{step}/"
    design=json.loads(z.read(prefix+"design.json"))
    wave_plan=plan["waves"][wave]
    check(design["wave"]==wave and design["method"]==wave_plan["arm"],"probe design")
    names={prefix+"design.json"}
    for s in wave_plan["seeds"]:
        base=f"{s}-{step}-1"
        rec=prefix+"receipts/"+base+".json"
        meta=prefix+"evidence/"+base+".json"
        npz=prefix+"evidence/"+base+".npz"
        names.update([rec,meta,npz])
        r=json.loads(z.read(meta))
        check(r["wave"]==wave and r["seed"]==s and r["update"]==step and r["model"]==plan["local"]
              and r["snapshot"]==design["checkpoints"][str(s)][str(step)]["checkpoint"]
              and r["file"]==pub.hashlib.sha256(z.read(npz)).hexdigest()
              and r["parent"]==json.loads(z.read(rec))["file"],"probe provenance")
    check(set(z.namelist())==names,"probe members")


def transfer(host,remote,path,plan):
    category,key=path.split("/",1)
    stem=key[:-5]
    dest=CACHE/category/key
    if category=="run":
        wave,part=key.split("/")
        check(wave in plan["waves"] and part=="forecast-384.json","prediction path")
        dest=CACHE/"forecasts"/(wave+"-forecast384.json")
        fetch(host,remote,path,dest)
        f=load(dest)
        check(f["model"]==plan["forecast"] and 384<=f["at_update"]<512 and
              set(f["rows"])==set(map(str,plan["waves"][wave]["seeds"])),"forecast identity")
        upload(dest)
    elif category=="records":
        check(stem in plan["waves"],"unregistered wave")
        fetch(host,remote,path,dest)
        r=load(dest);w=plan["waves"][stem]
        check(r["design"]==digest(BASE/"design.json") and r["method"]==w["arm"] and
              r["seeds"]==w["seeds"] and r["clock"]["rc"]==0 and
              r["total_decisions"]==67108864 and r["archive"]["files"]==104,"training evidence")
        file=stem+".tar.zst"
        check(r["archive"]["name"]==file,"bundle name")
        archive=CACHE/"bundles"/file
        fetch(host,remote,"bundles/"+file,archive,r["archive"]["sha256"])
        check(archive.stat().st_size==r["archive"]["bytes"],"tar size")
        archive_names(archive,r)
        upload(archive)
        upload(dest)
    elif category=="bundles":
        probe=re.fullmatch(r"(c\d\d-[A-Za-z_]+)-probe(128|384)",stem)
        check(stem=="behavior-inputs" or (stem.endswith("-eval") and stem[:-5] in plan["waves"])
              or (probe and probe[1] in plan["waves"]),"unknown")
        fetch(host,remote,path,dest)
        meta=load(dest)
        file=stem+".zip"
        check(meta["name"]==file,"zip")
        target=dest.with_suffix(".zip")
        fetch(host,remote,"bundles/"+file,target,meta["sha256"])
        with zipfile.ZipFile(target) as z:
            check(len(z.namelist())==len(set(z.namelist()))==meta["files"] and
                  not any(".." in k or k.startswith("/") for k in z.namelist()) and z.testzip() is None,"zip integrity")
            if stem.endswith("-eval"):
                w=stem[:-5]
                names={"analysis/"+w+".json","records/"+w+".json","review/"+w+".json"}
                names.update(f"scores/{w}-{u}.{e}" for u in POINTS for e in ("time","json"))
                check(set(z.namelist())==names,"scores")
            elif probe:check_probe(z,probe[1],int(probe[2]),plan)
            else:check(z.read("design.json")== (BASE/"design.json").read_bytes(),"wrong design")
        upload(target)
    elif category=="review":
        check(key in [f"c{i:02d}.json" for i in range(1,9)]+["complete.json"],"block")
        fetch(host,remote,path,dest)
        upload(dest)
    elif category=="shadow":
        check(key=="complete.json","probe close")
        dest=CACHE/category/"shadow-complete.json"
        fetch(host,remote,path,dest)
        upload(dest)
    elif category=="status":
        check(key in ("finished.json","screen.json"),"status")
        fetch(host,remote,key,dest)
        upload(dest)
    else:raise ValueError("category")


def available(host,root,plan):
    cmd=('for f in bundles/*.json run/*/forecast-384.json records/*.json review/c??.json review/complete.json shadow/complete.json; '
         'do if test -s "$f"; then echo "$f"; fi; done; '
         'for f in screen.json finished.json; do if test -s "$f"; then echo "status/$f"; fi; done')
    data=read(host,root,"{ sha256sum design.json; "+cmd+"; }").decode().splitlines()
    check(data[0].split()[0]==digest(BASE/"design.json"),"different host plan")
    return sorted(set(data[1:]))


def run(host,root,once):
    plan=load(BASE/"design.json")
    CACHE.mkdir(exist_ok=True,parents=True)
    ledger=CACHE/"verified.json"
    seen=set(load(ledger)["assets"]) if ledger.exists() else set()
    while time.time()<plan["latest_planned"]+24*3600:
        try:
            ready=available(host,root,plan)
            pub.say("available",len(ready),"sent",len(seen))
            for path in ready:
                if path in seen:continue
                try:
                    transfer(host,root,path,plan)
                    seen.add(path)
                    tmp=ledger.with_suffix(".new")
                    tmp.write_text(json.dumps(dict(assets=sorted(seen),design=digest(BASE/"design.json")))+"\n")
                    tmp.replace(ledger)
                except (OSError,ValueError,KeyError,subprocess.SubprocessError,zipfile.BadZipFile) as e:
                    pub.say("retry retained",path,str(e)[:160])
                    if once:raise
            if {"review/complete.json","shadow/complete.json"}<=seen and set(ready)==seen:
                pub.say("complete",len(seen));return
            if once:return
        except (OSError,ValueError,KeyError,subprocess.SubprocessError) as e:
            if once:raise
            pub.say("connection retry",str(e)[:160])
        time.sleep(150)
    raise TimeoutError("publication window finished; training is independent")


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("host")
    a.add_argument("directory")
    a.add_argument("--once",action="store_true")
    args=a.parse_args()
    run(args.host,args.directory,args.once)
