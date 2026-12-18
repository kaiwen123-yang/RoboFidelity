"""One finite local transfer for this campaign. No remote writes, git pushes, or log edits."""
from __future__ import annotations
import argparse
import datetime as dt
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import tempfile
import time
import zipfile

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools")]
from tools import rf_stage_report as report
from tools.rf_six_campaign import load,check
from tools.rf_six_export import filehash
from robofidelity.stages import ORDER,SEEDS
from tools.rf_six_evaluate import STEPS

REPO="kaiwen123-yang/RoboFidelity"
TAG="rf-stages-20261218"
CACHE=ROOT/"local"/TAG
SSH=["ssh","-T","-o","BatchMode=yes","-o","ConnectTimeout=40","-o","ServerAliveInterval=20",
     "-o","ServerAliveCountMax=3"]


def say(*args):
    print(dt.datetime.now().astimezone().isoformat(timespec="seconds"),*args,flush=True)


def remote(host,root,cmd,timeout=300):
    check(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]+",host) and
          re.fullmatch(r"/[A-Za-z0-9._/-]+/stages18",root) and ".." not in root,"invalid source")
    # A jump-host helper can inherit a pipe writer on Windows. Wait only on
    # the SSH client, so its timeout does not also wait for a pipe reader.
    with tempfile.TemporaryFile() as dest:
        subprocess.run([*SSH,host,"cd "+root+" && "+cmd],stdin=subprocess.DEVNULL,
                       stdout=dest,timeout=timeout,check=True)
        dest.seek(0)
        return dest.read()


def asset_state():
    info=json.loads(subprocess.check_output(["gh","api",f"repos/{REPO}/releases/tags/{TAG}"],timeout=60))
    check(info["tag_name"]==TAG and not info["draft"],"release identity")
    return {a["name"]:(a["size"],a["digest"]) for a in info["assets"]}


def upload(path):
    expected=(path.stat().st_size,"sha256:"+filehash(path))
    prior=asset_state()
    if path.name not in prior:
        subprocess.run(["gh","release","upload",TAG,str(path),"-R",REPO],check=True,timeout=600)
        prior=asset_state()
    check(prior[path.name]==expected,"published digest mismatch "+path.name)
    say("published and checked",path.name,*expected)


def store(path,raw):
    if path.exists():
        check(hashlib.sha256(raw).hexdigest()==filehash(path),"refusing replacement "+path.name)
        return
    path.parent.mkdir(exist_ok=True,parents=True)
    temp=path.with_suffix(path.suffix+".partial")
    temp.write_bytes(raw)
    temp.replace(path)


def verify_names(path,arm):
    expected={arm+"-verified.json",arm+"/blocks.jsonl",arm+"/run.json",arm+"/complete.json"}
    for s in SEEDS:
        prefix=f"{arm}/{s}/"
        expected.update(prefix+x for x in ("start.json","result.json","progress.jsonl"))
        expected.update(prefix+f"update-{u:06d}.pt" for u in (1,*STEPS))
    names=subprocess.check_output(["tar","-tf",str(path)],text=True,timeout=90).splitlines()
    check(len(names)==100 and set(names)==expected,"unexpected archive member")


def publish_wave(host,root,arm):
    check(arm in ORDER,"unknown arm")
    record=CACHE/"records"/(arm+"-512.json")
    archive=CACHE/"records"/(arm+".tar.zst")
    raw=remote(host,root,"cat records/"+record.name)
    json.loads(raw)
    store(record,raw)
    r=report.training(record,arm)
    a=r["archive"]
    if not archive.exists():
        data=remote(host,root,"cat records/"+archive.name,600)
        check(len(data)==a["bytes"] and hashlib.sha256(data).hexdigest()==a["sha256"],"download")
        store(archive,data)
    check(archive.stat().st_size==a["bytes"] and filehash(archive)==a["sha256"],"archive digest")
    verify_names(archive,arm)
    upload(archive)
    upload(record)


def snapshot(host,root):
    names=["full/finished.json","scores/finished.json"]
    end=json.loads(remote(host,root,"cat scores/finished.json"))
    check(end["design"]==filehash(report.DESIGN) and not end["failed"],"missing panels")
    for arm in ORDER:
        for u in STEPS:
            key=f"{arm}-{u}"
            suffixes=(".ref.json",) if end["batches"][key]["reused"] else (".json",".time")
            names.extend("scores/"+key+x for x in suffixes)
    data=remote(host,root,"tar -czf - "+" ".join(names))
    with tarfile.open(fileobj=io.BytesIO(data),mode="r:gz") as t:
        check(t.getnames()==names,"unexpected evaluation file")
        for m in t.getmembers():
            check(m.isfile() and 0<m.size<=4*1024**2,"invalid evaluation file")
            store(CACHE/m.name,t.extractfile(m).read())
    summary,rows=report.summarize(CACHE)
    if not (CACHE/"summary.json").exists() and not (CACHE/"scores.csv").exists():
        report.old.output(CACHE,summary,rows,True)
    report.old.output(CACHE,summary,rows,False)
    out=io.BytesIO()
    with zipfile.ZipFile(out,"w") as z:
        for name in [*names,*("records/"+a+"-512.json" for a in ORDER),"summary.json","scores.csv"]:
            z.writestr(zipfile.ZipInfo(name),(CACHE/name).read_bytes(),compress_type=zipfile.ZIP_DEFLATED)
    store(CACHE/"stage-evidence.zip",out.getvalue())
    for name in ("stage-evidence.zip","scores.csv","summary.json"):
        upload(CACHE/name)


def inventory(host,root):
    markers=["records/"+a+"-512.json" for a in ORDER]+["full/finished.json","scores/finished.json"]
    cmd="for n in "+" ".join(markers)+'; do if test -s "$n"; then echo "$n"; fi; done'
    data=remote(host,root,"{ sha256sum design.json; "+cmd+"; }").decode().splitlines()
    check(data[0].split()[0]==filehash(report.DESIGN) and set(data[1:])<=set(markers),"remote identity")
    return set(data[1:])


def transfer(host,root,once=False):
    limit=time.monotonic()+12*3600
    sent=set()
    while time.monotonic()<limit:
        try:
            ready=inventory(host,root)
            say("available",sorted(ready))
            for arm in ORDER:
                if arm not in sent and "records/"+arm+"-512.json" in ready:
                    try:
                        publish_wave(host,root,arm)
                        sent.add(arm)
                    except (OSError,ValueError,subprocess.SubprocessError) as e:
                        say("retained for retry",arm,str(e))
            if "scores/finished.json" in ready:
                done=json.loads(remote(host,root,"cat scores/finished.json"))
                if done["failed"]:
                    raise RuntimeError("incomplete evaluation, inspect retained records")
                if len(sent)==len(ORDER):
                    snapshot(host,root)
                    say("complete",len(sent),"waves")
                    return
            if once:
                return
        except (OSError,ValueError,subprocess.SubprocessError) as e:
            if once:
                raise
            say("retry after connection or validation error",str(e))
        time.sleep(120)
    raise TimeoutError("transfer window ended, no training affected")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host",help="local SSH alias")
    parser.add_argument("root",help="existing remote experiment directory")
    parser.add_argument("--check",action="store_true",help="read status without sending files")
    parser.add_argument("--once",action="store_true",help="handle only currently available outputs")
    a=parser.parse_args()
    if a.check:
        say("read only",sorted(inventory(a.host,a.root)))
    else:
        transfer(a.host,a.root,a.once)
