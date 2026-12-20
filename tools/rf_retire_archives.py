"""Reconcile legacy D54 artifacts against GitHub. Only remove whole duplicate packages."""
import argparse
from pathlib import Path
import json
import hashlib
import stat
import os
from datetime import datetime,timezone,timedelta
import zipfile
import subprocess
from collections import Counter

PACKAGES = ("artifacts/*.tar.zst","six/records/*.tar.zst","stages18/records/*.tar.zst",
            "worlds18/bundles/*.zip","gain18/bundles/*.zip","quality18/bundles/*.zip")
SUFFIXES = (".avi",".mp4",".mov",".webm",".gif",".mkv")


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def inspect(base,apply):
    root=base.resolve(strict=True)
    if root.name!="robofidelity-20261217" or root.parent!=Path("/root/autodl-tmp"):
        raise ValueError("wrong workspace")
    audit=root/"audit20"
    catalog=json.loads((audit/"inventory.json").read_bytes())
    release=catalog["assets"]
    shipped=json.loads((root/"behave18/shipping/verified.json").read_bytes())["assets"]
    checked=[v["id"] for v in shipped.values() if str(v["id"]) in release
             and (v["sha256"],v["bytes"])==(release[str(v["id"])]["sha256"],release[str(v["id"])]["bytes"])]
    hashes={a["sha256"]:k for k,a in release.items()}
    matches={}
    for folder in ("stages18","quality18","gain18","worlds18","six","artifacts","runs","inputs"):
        for p in (root/folder).rglob("*"):
            if not p.is_file() or p.is_symlink() or p.stat().st_size not in sizes:
                continue
            key=hashes.get(sha(p))
            if key: matches.setdefault(key,[]).append(str(p.relative_to(root)))
    receipt=dict(verified_live=sorted(checked),matches=matches,packages={},unmatched_packages=[],
                 member_video=[],removed_bytes=0,apply=apply,source=sha(Path(__file__)))
    blocked=set()
    for d in Path("/proc").glob("[0-9]*/fd"):
        for f in d.glob("*"):
            try: blocked.add(os.readlink(f))
            except OSError: pass
    for pattern in PACKAGES:
        for p in sorted(root.glob(pattern)):
            rel=str(p.relative_to(root))
            h=sha(p)
            key=hashes.get(h)
            if key is None or int(key) not in catalog["local_verified"]:
                receipt["unmatched_packages"].append(rel)
                continue
            a=release[key]
            s=p.lstat()
            if (not stat.S_ISREG(s.st_mode) or s.st_size!=a["bytes"] or p.resolve()!=p or
                    str(p) in blocked or s.st_nlink!=1 or a["name"]!=p.name):
                raise ValueError(rel)
            if p.suffix==".zip":
                with zipfile.ZipFile(p) as z:
                    if z.testzip():raise ValueError(rel)
                    members=z.namelist()
            else:
                members=subprocess.check_output(["tar","--zstd","-tf",str(p)],text=True).splitlines()
            receipt["member_video"] += [x for x in members if x.lower().endswith(SUFFIXES)]
            receipt["packages"][rel]=dict(id=int(key),sha256=h,bytes=s.st_size,members=len(members))
    out=audit/("retired.json" if apply else "preview.json")
    if out.exists() and apply:raise FileExistsError(out)
    if apply:
        preview=json.loads((audit/"preview.json").read_bytes())
        if preview["packages"]!=receipt["packages"] or preview["source"]!=receipt["source"]:
            raise ValueError("plan changed")
        for rel,v in receipt["packages"].items():
            p=root/rel
            if p.resolve(strict=True)!=p or p.stat().st_nlink!=1 or sha(p)!=v["sha256"]:
                raise ValueError(rel)
            p.unlink()
            receipt["removed_bytes"]+=v["bytes"]
            v["unlinked"]=True
    receipt["at"]=datetime.now(timezone(timedelta(hours=8))).isoformat()
    out.write_text(json.dumps(receipt,sort_keys=True,indent=2)+"\n")
    seen=set(map(str,checked+catalog["local_verified"]))|set(matches)
    print("unresolved",[(k,v["name"]) for k,v in release.items() if k not in seen])
    print(len(receipt["packages"]),sum(v["bytes"] for v in receipt["packages"].values()),
          receipt["member_video"],receipt["unmatched_packages"],receipt["removed_bytes"])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("base",type=Path)
    p.add_argument("--apply",action="store_true")
    args=p.parse_args()
    sizes={a["bytes"] for a in json.loads((args.base/"audit20/inventory.json").read_bytes())["assets"].values()}
    inspect(args.base,args.apply)
