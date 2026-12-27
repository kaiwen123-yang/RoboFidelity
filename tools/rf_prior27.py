"""Read surviving P08 payloads in the eleven known historical roots. Never writes on the source host."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import stat
import sys
import zipfile

SOURCES=("b0d509a99f07 cb4921852235 569d3f8ca149 c6c4089bb73d 759f54b8b45e 2aaa54f9ab4d "
         "0a2ca64c33fc ba9bb6b53a8a 101c92a4f024 5ff77da41988 3ae68421af29").split()


def require(ok,why):
    if not ok:
        raise ValueError(why)


def regular(path,root,details):
    require(path.resolve().is_relative_to(root) and not path.is_symlink(),"not a regular descendant")
    h=hashlib.sha256()
    n=0
    lines=0
    invalid=0
    ext=path.suffix.lower()
    with path.open("rb") as f:
        before=os.fstat(f.fileno())
        require(stat.S_ISREG(before.st_mode),"file type")
        if ext==".jsonl":
            for row in f:
                h.update(row)
                n+=len(row)
                if row.strip():
                    lines+=1
                    try:
                        json.loads(row)
                    except (ValueError,UnicodeError):
                        invalid+=1
        else:
            for part in iter(lambda:f.read(1<<20),b""):
                h.update(part)
                n+=len(part)
        if ext in (".pt",".npz",".zip"):
            f.seek(0)
            if zipfile.is_zipfile(f):
                f.seek(0)
                with zipfile.ZipFile(f) as archive:
                    details["zip_checks"]+=1
                    details["zip_entries"]+=len(archive.infolist())
                    require(archive.testzip() is None,"historical CRC")
        elif ext==".json":
            f.seek(0)
            try:
                json.load(f)
            except (ValueError,UnicodeError):
                invalid+=1
        after=os.fstat(f.fileno())
        require(before.st_size==after.st_size==n and before.st_mtime_ns==after.st_mtime_ns,"concurrent edit")
    details["jsonl_rows"]+=lines
    details["json_parse_errors"]+=invalid
    return n,h.hexdigest()


def walk(base):
    base=base.resolve()
    full={}
    for code in SOURCES:
        prefix="p04-dev-"+code
        project=base/("MCP-RL-p04-"+code)/"work/p04"
        require(project.is_dir() and project.resolve()==project,"root mapping")
        totals=Counter()
        by_type=Counter()
        sizes=Counter()
        tasks={}
        for result in sorted(project.glob("P04-dev-P8-*/result.json")):
            root=result.parent
            require(root.resolve()==root and not result.is_symlink(),"task path")
            receipt=json.loads(result.read_bytes())
            require(receipt["source"].startswith(code) and receipt["id"]==root.name,"result origin")
            names={}
            for file in sorted(root.rglob("*")):
                if file.is_symlink():
                    totals["symlinks_skipped"]+=1
                    continue
                if not file.is_file():
                    continue
                n,h=regular(file,root,totals)
                name=file.relative_to(root).as_posix()
                names[name]=[n,h]
                by_type[file.suffix.lower()]+=1
                sizes[file.suffix.lower()]+=n
            digest=hashlib.sha256(json.dumps(names,sort_keys=True,separators=(",",":")).encode()).hexdigest()
            tasks[root.name]=[len(names),sum(x[0] for x in names.values()),digest,names["result.json"][1]]
        require(bool(tasks),"empty source")
        full[prefix]=dict(types=dict(by_type),bytes=dict(sizes),statistics=dict(totals),tasks=tasks)
        print(prefix,len(tasks),sum(by_type.values()),sum(sizes.values()),file=sys.stderr,flush=True)
    return dict(schema="rf.prior27.v1",sources=full,
                columns=["regular_count","bytes","inventory_sha256","result_sha256"],
                scope="Files present under the task directories on D57. Unavailable historical archives are not inferred.")


def reconcile(witness,origin):
    published=origin["releases"]
    require(witness["sources"].keys()==published.keys(),"all tags")
    total=Counter()
    for k,group in witness["sources"].items():
        published_rows=published[k]["rows"]
        require(group["tasks"].keys()==published_rows.keys(),"all tasks")
        n,amount=0,0
        for task,(count,size,digest,result) in group["tasks"].items():
            require(result==published_rows[task]["raw_sha256"] and count>=1 and
                    size>=published_rows[task]["raw_bytes"] and len(digest)==64,"receipt")
            n+=count
            amount+=size
        require(n==sum(group["types"].values()) and amount==sum(group["bytes"].values()),"accounting")
        total.update(group["statistics"])
        total.update(tasks=len(group["tasks"]),files=n,bytes=amount)
    return dict(total)


if __name__=="__main__":
    print(json.dumps(walk(Path(sys.argv[1])),sort_keys=True,allow_nan=False,separators=(",",":")))
