"""Read a fixed RoboFidelity release inventory without extracting archives or executing their contents."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import tempfile
import time
from urllib.parse import urlsplit
import zipfile

ROOT=Path(__file__).resolve().parents[1]
REPO="kaiwen123-yang/RoboFidelity"
CHUNK=1<<20


def check(value,reason):
    if not value:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_bytes())


def filehash(stream):
    h=hashlib.sha256()
    n=0
    for chunk in iter(lambda:stream.read(CHUNK),b""):
        h.update(chunk)
        n+=len(chunk)
    return [n,h.hexdigest()]


def pin():
    groups=read(ROOT/"data/review26/releases.json")["releases"]
    z={k:v["assets"] for k,v in groups.items()}
    z["rf-dev26-20261226"]=read(ROOT/"data/review27/sources.json")["releases"]["dev26"]
    return z


def summarize(items):
    sizes=Counter()
    counts=Counter()
    for name,(n,h) in items.items():
        check(isinstance(n,int) and n>=0 and re.fullmatch("[a-f0-9]{64}",h), "member")
        suffix=Path(name).suffix.lower()
        k=suffix if re.fullmatch(r"\.[a-z0-9_]{1,12}",suffix) else "other"
        counts[k]+=1
        sizes[k]+=n
    payload=json.dumps(items,sort_keys=True,separators=(",",":")).encode()
    return dict(counts=counts,expanded=sizes,member_digest=hashlib.sha256(payload).hexdigest())


def inspect(stream,name,decoder=None):
    """All regular member bytes. Zip CRC and any available SHA-256 member catalogue are independent checks."""
    stream.seek(0)
    entries={}
    validated=0
    nonregular=0
    def take(path,source,expected):
        check(path not in entries,"duplicate member")
        result=filehash(source)
        check(expected is None or result[0]==expected,"size")
        entries[path]=result
    if name.endswith((".zip",".npz")):
        with zipfile.ZipFile(stream) as z:
            for item in z.infolist():
                if item.is_dir():
                    nonregular+=1
                    continue
                with z.open(item) as f:
                    take(item.filename,f,item.file_size)
            if "members.json" in entries:
                manifest=json.loads(z.read("members.json"))
                check(set(manifest)==entries.keys()-{"members.json"},"catalog coverage")
                for path,spec in manifest.items():
                    n,h=entries[path]
                    if isinstance(spec,dict):
                        check(spec.get("bytes",n)==n,"catalog size")
                        spec=spec["sha256"]
                    check(h==spec,"catalog digest")
                    validated+=1
    elif name.endswith(".zst"):
        stream.seek(0)
        def unpack(pipe):
            nonlocal nonregular
            if name.endswith(".tar.zst"):
                with tarfile.open(fileobj=pipe,mode="r|") as tar:
                    for ent in tar:
                        if not ent.isfile():
                            nonregular+=1
                            continue
                        with tar.extractfile(ent) as f:
                            take(ent.name,f,ent.size)
                for chunk in iter(lambda:pipe.read(CHUNK),b""):
                    pass
            else:
                take(name[:-4],pipe,None)
        if decoder is None:
            with subprocess.Popen(["zstd","-dqc"],stdin=stream,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL) as p:
                unpack(p.stdout)
                check(p.wait()==0,"zstd stream")
        else:
            with decoder(stream) as pipe:
                unpack(pipe)
    else:
        if name.endswith(".json"):
            json.load(stream)
            stream.seek(0)
        take(name,stream,None)
    return dict(**summarize(entries),nonregular=nonregular,manifest_verified=validated)


def asset_location(identifier):
    import requests
    sys.path.insert(0,str(ROOT))
    from tools.rf_behavior_ship_d54 import dedicated_token
    headers={"Accept":"application/octet-stream","User-Agent":"RoboFidelity-verification"}
    token=dedicated_token()
    if token:
        headers["Authorization"]="Bearer "+token
    endpoint=f"https://api.github.com/repos/{REPO}/releases/assets/{int(identifier)}"
    with requests.get(endpoint,headers=headers,allow_redirects=False,stream=True,timeout=(15,50)) as r:
        address=r.headers.get("Location","")
        check(r.status_code==302 and urlsplit(address).scheme=="https" and
              urlsplit(address).netloc=="release-assets.githubusercontent.com","asset redirect")
    return address


@contextmanager
def buffer(row,folder,local):
    key,n,h=row
    if h in local:
        path=local[h]
        if path.is_file():
            with path.open("rb") as f:
                if filehash(f)==[n,h]:
                    f.seek(0)
                    yield f,"local"
                    return
    import requests
    link=asset_location(key)
    with tempfile.TemporaryFile(dir=folder) as f,requests.Session() as session:
        # GitHub's API uses the operator's academic acceleration. The signed storage URL needs no
        # GitHub credentials, environment auth or additional redirects.
        session.trust_env=False
        with session.get(link,stream=True,allow_redirects=False,timeout=(20,120)) as r:
            check(r.status_code==200,"asset content")
            digest=hashlib.sha256()
            for chunk in r.iter_content(chunk_size=CHUNK):
                f.write(chunk)
                digest.update(chunk)
                check(f.tell()<=n,"long asset")
        check(f.tell()==n and digest.hexdigest()==h,"asset digest")
        f.seek(0)
        yield f,"remote"


def process(item,folder,local,prior):
    tag,name,row=item
    i,n,h=row
    target=folder/f"{i}.json"
    stamp=dict(tag=tag,name=name,id=i,bytes=n,sha256=h)
    def same(d):
        return all(d[k]==v for k,v in stamp.items())
    if target.exists():
        check(same(read(target)),"cached identity")
        return True
    def record(d):
        tmp=target.with_suffix(".pending")
        tmp.write_bytes((json.dumps(dict(**stamp,**d),sort_keys=True)+"\n").encode())
        tmp.replace(target)
        print("verified",i,n,d["source"],flush=True)
    if prior and (prior/target.name).exists():
        z=read(prior/target.name)
        if same(z) and z.get("source") in ("full","onsite") and "json_count" in z and z.get("members"):
            check(all(len(v)==2 and v[1] for v in z["members"].values()),"old proof")
            record(dict(**summarize(z["members"]),nonregular=None,manifest_verified=None,source="previous_full"))
            return True
    for trial in range(4):
        try:
            with buffer(row,folder,local) as (f,source):
                stats=inspect(f,name)
            record(dict(**stats,source=source))
            return True
        except Exception as exc:
            # Do not emit exception text. Network libraries can include a signed redirect target.
            msg=type(exc).__name__
            if type(exc) is ValueError and str(exc) in ("asset redirect","asset content","asset digest","long asset",
                "catalog digest","catalog size","catalog coverage","duplicate member","size","zstd stream"):
                msg+="/"+str(exc)
            print("issue",i,trial,msg,flush=True)
            if type(exc) in (ValueError,zipfile.BadZipFile,tarfile.ReadError) and msg not in (
                    "ValueError/asset redirect","ValueError/asset content","ValueError/asset digest"):
                break
            time.sleep(2*(trial+1))
    return False


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--inventory",type=Path)
    p.add_argument("--prior",type=Path)
    p.add_argument("--reuse",type=Path,help="JSON of site-relative paths to [bytes, sha256]")
    p.add_argument("--workers",type=int,choices=(1,2),default=2)
    p.add_argument("--only",type=int,nargs="+")
    p.add_argument("--skip-videos",action="store_true")
    opts=p.parse_args()
    base=Path.cwd().resolve()
    folder=opts.output.resolve()
    folder.mkdir(parents=True,exist_ok=True)
    index=pin()
    if opts.inventory:
        check(read(opts.inventory)==index,"inventory drift")
    local={}
    if opts.reuse:
        for rel,(n,h) in read(opts.reuse).items():
            path=base/rel
            if path.suffix not in (".zip",".npz",".zst",".json",".csv",".mp4",".md",".html"):
                continue
            if path.is_relative_to(base) and path.resolve()==path and path.is_file() and path.stat().st_size==n:
                local[h]=path
    inputs=[(tag,name,row) for tag,entries in index.items() for name,row in entries.items()
            if (not opts.only or row[0] in opts.only) and not (opts.skip_videos and name.endswith(".mp4"))]
    check(len(inputs)==len({r[0] for tag,n,r in inputs})>0,"inventory IDs")
    inputs.sort(key=lambda item:(item[2][2] not in local,-item[2][1]))
    print("scope",len(inputs),sum(x[2][1] for x in inputs),"local candidates",sum(x[2][2] in local for x in inputs),flush=True)
    with ThreadPoolExecutor(opts.workers) as pool:
        results=list(pool.map(lambda task:process(task,folder,local,opts.prior),inputs))
    failed=[row[0] for flag,(_,name,row) in zip(results,inputs) if not flag]
    print("complete",sum(results),"of",len(results),"failed",failed,flush=True)
    if failed:
        raise SystemExit(1)


if __name__=="__main__":
    main()
