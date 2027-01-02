"""Check P08 archive provenance and original directory digests offline. Never downloads or loads a model."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path,PurePosixPath
import re
import sys
import tarfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.rf_recover02 import check,digest_index,expected_prefix,stream


def read(path):
    return json.loads(path.read_bytes())


def check_group(key,plan,verified,earlier):
    """Combine the surviving file inventory and missing members, without trusting their claimed totals."""
    expected_prefix(key,plan)
    check([verified[k] for k in ("archive","tag","asset_id","bytes","sha256")]==
          [plan[k] for k in ("part","tag","asset_id","part_bytes","part_sha256")],"actual asset")
    check(verified["retired"].keys()==plan["files"].keys(),"retired paths")
    keep=verified["kept"]
    more=verified["retired"]
    check(not keep.keys()&more.keys() and "result.json" in keep,"no overwrites")
    all_entries={**keep,**more}
    for name,(length,digest) in all_entries.items():
        path=PurePosixPath(name)
        check(length>=0 and re.fullmatch("[a-f0-9]{64}",digest) and not path.is_absolute()
              and path.as_posix()==name and name not in (".","") and ".." not in path.parts
              and "\\" not in name and ":" not in name,"relative inventory")
        if name in more:
            check(plan["files"][name]==length and path.suffix in (".npz",".pt"),"missing member")
    check(digest_index(keep)==verified["retained_index_sha256"],"retained signature")
    restored=[len(all_entries),sum(z[0] for z in all_entries.values()),digest_index(all_entries),keep["result.json"][1]]
    check(restored==earlier and restored[2]==verified["restored_index_sha256"],"original directory")
    return dict(kept=len(keep),recovered=len(more),kept_bytes=sum(v[0] for v in keep.values()),
                recovered_bytes=sum(v[0] for v in more.values()),archive_bytes=verified["bytes"])


def verify(data,root=ROOT):
    earlier=read(root/"data/review27/predecessor-files.json")["sources"]
    index=read(root/"data/review02/p08-paths.json")["tasks"]
    releases=read(root/"data/review26/p08.json")["releases"]
    check(data["tasks"].keys()==index.keys(),"all affected tasks")
    check(data["schema"]=="rf.p08.stream-proof.v1","schema")
    assets=set()
    tags=Counter()
    totals=Counter()
    for name,item in data["tasks"].items():
        p=index[name]
        tag=p["tag"]
        q=releases[tag]["rows"][name]
        check([q[k] for k in ("asset_id","tar_bytes","tar_sha256")]==
              [item[k] for k in ("asset_id","bytes","sha256")] and q["asset_id"] not in assets,
              "duplicate asset or publication changed")
        assets.add(q["asset_id"])
        tags[tag]+=1
        totals.update(check_group(name,p,item,earlier[tag]["tasks"][name]))
    return dict(assets=len(assets),tags=dict(tags),**dict(totals))


def locate(task,name,plan,proof):
    check(name in proof["retired"] and name in plan["files"],"missing recovery key")
    length,expected=proof["retired"][name]
    return dict(task=task,name=name,asset_id=plan["asset_id"],archive=plan["part"],
                archive_sha256=plan["part_sha256"],member=expected_prefix(task,plan)+name,
                expected_bytes=length,sha256=expected,
                url="https://github.com/kaiwen123-yang/MCP-RL/releases/download/"+plan["tag"]+"/"+plan["part"])


def recover(task,name,plan,proof,archive,output=None):
    """Check the complete tar first, then only the requested member. Refuse any existing destination."""
    info=locate(task,name,plan,proof)
    check(archive.is_file() and archive.stat().st_size==plan["part_bytes"],"specific archive required")
    with archive.open("rb") as file:
        measured=stream(task,plan,file)
        check(all(measured["files"][k]==v for k,v in proof["retired"].items()),"contents changed")
        if output is None:
            return info
        check(not output.is_symlink() and not output.exists() and output.suffix==PurePosixPath(name).suffix,
              "only a new file of the original type")
        file.seek(0)
        with tarfile.open(mode="r:",fileobj=file) as package:
            entry=package.getmember(info["member"])
            check(entry.isfile() and entry.size==info["expected_bytes"],"member record")
            with package.extractfile(entry) as source:
                raw=source.read()
    check(len(raw)==info["expected_bytes"] and hashlib.sha256(raw).hexdigest()==info["sha256"],"one file")
    with output.open("xb") as dest:
        dest.write(raw)
    with output.open("rb") as saved:
        h=hashlib.sha256()
        for piece in iter(lambda:saved.read(1<<20),b""):
            h.update(piece)
        check(h.hexdigest()==info["sha256"],"file readback")
    return info


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task")
    p.add_argument("--member")
    p.add_argument("--archive",type=Path)
    p.add_argument("--output",type=Path)
    args=p.parse_args()
    data=read(ROOT/"data/review02/p08-recovery.json")
    summary=verify(data)
    check(summary==data["counts"],"totals")
    if not args.task:
        check(not (args.member or args.archive or args.output),"provide both a task and a member")
        print(json.dumps(summary,indent=2))
    else:
        check(args.member and (not args.output or args.archive),"provide a member and an archive for writing")
        plan=read(ROOT/"data/review02/p08-paths.json")["tasks"][args.task]
        group=data["tasks"][args.task]
        info=locate(args.task,args.member,plan,group)
        if args.archive:
            recover(args.task,args.member,plan,group,args.archive,args.output)
        print(json.dumps(info,indent=2))
