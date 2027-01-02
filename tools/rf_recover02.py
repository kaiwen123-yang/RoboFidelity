"""Check old P08 tar streams without writing or loading model objects. No remote mutation."""
from __future__ import annotations

import hashlib
import json
from pathlib import PurePosixPath
import re
import tarfile


def check(condition,reason):
    if not condition:
        raise ValueError(reason)


def digest_index(entries):
    return hashlib.sha256(json.dumps(entries,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def expected_prefix(key,record):
    check(re.fullmatch(r"P04-dev-P8-[a-zA-Z0-9_-]+",key),"task name")
    check(re.fullmatch(r"p04-dev-[a-f0-9]{12}",record["tag"]),"P08 origin")
    return "MCP-RL-p04-"+record["tag"].split("-")[-1]+"/work/p04/"+key+"/"


class Reader:
    """Consume at most the published length plus one sentinel byte."""
    def __init__(self,source,limit):
        self.source=source
        self.remaining=limit
        self.h=hashlib.sha256()

    def read(self,n):
        result=self.source.read(min(n,self.remaining+1))
        check(len(result)<=self.remaining,"more bytes than declared")
        self.h.update(result)
        self.remaining-=len(result)
        return result


def stream(key,record,raw):
    prefix=expected_prefix(key,record)
    check(record["part"]==key+"-0000.tar" and 0<record["part_bytes"]<=512*1024**2,
          "specific published tar only")
    f=Reader(raw,record["part_bytes"])
    files={}
    names=set()
    outside=0
    manifest=None
    with tarfile.open(fileobj=f,mode="r|",bufsize=1024*1024) as archive:
        for info in archive:
            path=PurePosixPath(info.name)
            check(not path.is_absolute() and ".." not in path.parts and "\\" not in info.name
                  and info.name not in names and len(names)<50000,"unsafe or duplicate member")
            names.add(info.name)
            if info.isdir():
                continue
            check(info.isfile() and not info.issparse() and info.size<=record["part_bytes"],"member type")
            h=hashlib.sha256()
            size=0
            with archive.extractfile(info) as body:
                for chunk in iter(lambda:body.read(1024*1024),b""):
                    h.update(chunk)
                    size+=len(chunk)
            check(size==info.size,"member length")
            if info.name.startswith(prefix):
                files[info.name[len(prefix):]]=[size,h.hexdigest()]
            else:
                outside+=1
                if info.name=="members.json":
                    manifest=h.hexdigest()
    while f.read(1024*1024):
        pass
    check(not f.remaining and f.h.hexdigest()==record["part_sha256"],"published hash")
    for k,n in record["files"].items():
        check(k in files and files[k][0]==n,"retired member")
    return dict(files=files,other=outside,manifest=manifest,asset=record["asset_id"],
                bytes=record["part_bytes"],sha256=f.h.hexdigest())


def reconcile(key,record,observed,retained,original):
    expected_prefix(key,record)
    check(observed["asset"]==record["asset_id"] and observed["bytes"]==record["part_bytes"]
          and observed["sha256"]==record["part_sha256"],"asset identity")
    restored=retained.copy()
    changed={}
    for path,size in record["files"].items():
        check(path not in retained,"primary still present")
        item=observed["files"][path]
        check(item[0]==size and re.fullmatch(r"[0-9a-f]{64}",item[1]),"missing member")
        restored[path]=item
        changed[path]=item
    current=[len(restored),sum(r[0] for r in restored.values()),digest_index(restored),
             restored["result.json"][1]]
    check(current==original,"historical task signature mismatch")
    check(observed["files"]["result.json"]==retained["result.json"],"original result")
    return dict(archive=record["part"],tag=record["tag"],asset_id=observed["asset"],bytes=observed["bytes"],
                sha256=observed["sha256"],restored_index_sha256=current[2],retired=changed)
