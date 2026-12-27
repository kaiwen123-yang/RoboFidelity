"""Verify the day-start public GitHub inventory using existing copies or bounded RAM, without account access."""
from __future__ import annotations

import argparse
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import sys
import time
from urllib import parse,request,error

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools import rf_readback27 as rb


class Asset(request.HTTPRedirectHandler):
    def redirect_request(self,req,fp,code,msg,headers,newurl):
        dst=parse.urlsplit(newurl)
        rb.check(dst.scheme=="https" and dst.netloc=="release-assets.githubusercontent.com","storage redirect")
        return super().redirect_request(req,fp,code,msg,headers,newurl)


def decoder(stream):
    from zstandard import ZstdDecompressor
    return ZstdDecompressor().stream_reader(stream,read_across_frames=True,closefd=False)


def locate(roots,assets):
    pool=defaultdict(list)
    for _,name,(_,n,h) in assets:
        pool[Path(name).suffix,n].append(h)
    matches={}
    for root in roots:
        root=root.resolve()
        rb.check(root.is_dir(),"missing reuse directory")
        for f in root.rglob("*"):
            if not f.is_file() or not f.resolve().is_relative_to(root):
                continue
            allowed=pool.get((f.suffix,f.stat().st_size))
            if not allowed or all(h in matches for h in allowed):
                continue
            with f.open("rb") as disk:
                n,h=rb.filehash(disk)
            if h in allowed:
                matches[h]=f
    return matches


def download(tag,name,size,h):
    rb.check(0<size<=540000000,"unexpected public object size")
    url="https://github.com/"+rb.REPO+"/releases/download/"+parse.quote(tag,safe="")+"/"+parse.quote(name,safe="")
    rq=request.Request(url,headers={"User-Agent":"RoboFidelity-verifier","Accept-Encoding":"identity"})
    raw=io.BytesIO()
    digest=hashlib.sha256()
    with request.build_opener(Asset()).open(rq,timeout=90) as r:
        rb.check(r.status==200 and parse.urlsplit(r.url).netloc=="release-assets.githubusercontent.com","asset")
        for chunk in iter(lambda:r.read(rb.CHUNK),b""):
            rb.check(raw.tell()+len(chunk)<=size,"remote length")
            raw.write(chunk)
            digest.update(chunk)
    if raw.tell()!=size:
        raise EOFError("short public object")
    rb.check(digest.hexdigest()==h,"remote digest")
    raw.seek(0)
    return raw


def same(stamp,record):
    return all(record[k]==v for k,v in stamp.items())


def process(asset,folder,prior,local):
    tag,name,(i,n,h)=asset
    stamp=dict(tag=tag,name=name,id=i,bytes=n,sha256=h)
    saved=folder/f"{i}.json"
    if saved.exists():
        rb.check(same(stamp,rb.read(saved)),"identity changed")
        return True
    def record(stats,where):
        state=dict(**stamp,**stats,source=where)
        tmp=saved.with_suffix(".pending")
        tmp.write_bytes((json.dumps(state,sort_keys=True)+"\n").encode())
        tmp.replace(saved)
        print(i,n,where,flush=True)
        return True
    if str(i) in prior:
        prev=prior[str(i)]
        rb.check(same(stamp,prev),"prior stamp")
        if prev["source"]=="local":
            return record({k:prev[k] for k in ("expanded","counts","member_digest","manifest_verified","nonregular")},
                          "verified_site")
        rb.check(prev["source"]=="full" and prev.get("members") and "json_count" in prev,"full verification only")
        return record(dict(**rb.summarize(prev["members"]),nonregular=None,manifest_verified=None),"previous_full")
    if h in local:
        with local[h].open("rb") as disk:
            rb.check(rb.filehash(disk)==[n,h],"retained bytes changed")
            return record(rb.inspect(disk,name,decoder),"workstation")
    rb.check(not name.endswith(".mp4"),"use the already verified local research video")
    for retry in range(4):
        try:
            with download(tag,name,n,h) as stream:
                return record(rb.inspect(stream,name,decoder),"public_stream")
        except Exception as e:
            reason=type(e).__name__
            if isinstance(e,error.HTTPError):
                reason+="/"+str(e.code)
            if type(e) is ValueError and str(e) in ("catalog coverage","catalog digest","catalog size",
                                                    "duplicate member","asset","remote length","remote digest"):
                reason+="/"+str(e)
            print("issue",i,retry,reason,flush=True)
            if not isinstance(e,(error.URLError,TimeoutError,ConnectionError,OSError,EOFError)):
                break
            time.sleep(2*(retry+1))
    return False


def work():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--reuse",type=Path,nargs="*",default=[])
    p.add_argument("--prior",type=Path)
    p.add_argument("--only",type=int,nargs="+")
    p.add_argument("--workers",type=int,choices=(1,2),default=2)
    p.add_argument("--report",type=Path,help="Write the complete catalogue to a fresh file after all assets verify.")
    opts=p.parse_args()
    rb.check(not (opts.only and opts.report),"report requires the complete scope")
    assets=[(t,n,v) for t,q in rb.pin().items() for n,v in q.items() if not opts.only or v[0] in opts.only]
    rb.check(len(assets)==len({r[0] for _,_,r in assets})>0,"unique IDs")
    folder=opts.output.resolve()
    folder.mkdir(exist_ok=True,parents=True)
    seen=rb.read(opts.prior) if opts.prior else {}
    needed=[a for a in assets if str(a[2][0]) not in seen and not (folder/f"{a[2][0]}.json").is_file()]
    local=locate(opts.reuse,needed)
    assets.sort(key=lambda a:(str(a[2][0]) not in seen,a[2][2] not in local,-a[2][1]))
    print("catalogue",len(assets),"previous",len(assets)-len(needed),"local",len(local),flush=True)
    with ThreadPoolExecutor(opts.workers) as pool:
        results=list(pool.map(lambda x:process(x,folder,seen,local),assets))
    failed=[x[2][0] for flag,x in zip(results,assets) if not flag]
    print("finished",sum(results),"failed",failed,flush=True)
    if failed:
        raise SystemExit(1)
    if opts.report:
        verified=summary(folder)
        with opts.report.open("x",encoding="utf8",newline="\n") as f:
            json.dump(verified,f,sort_keys=True,indent=2,allow_nan=False)
            f.write("\n")


def summary(folder):
    source=rb.pin()
    out={}
    all_sources=Counter()
    for tag,records in source.items():
        versions=Counter()
        types=Counter()
        expanded=Counter()
        rows={}
        validated=0
        for name,(i,n,h) in records.items():
            x=rb.read(folder/f"{i}.json")
            rb.check(same(dict(tag=tag,name=name,id=i,bytes=n,sha256=h),x),"catalogue")
            versions[x["source"]]+=1
            all_sources[x["source"]]+=1
            types.update(x["counts"])
            expanded.update(x["expanded"])
            rb.check(len(x["member_digest"])==64 and set(x["member_digest"])<=set("0123456789abcdef"),
                     "absent seal")
            rb.check(x["source"] in ("workstation","verified_site","public_stream","previous_full"),
                     "unknown verification method")
            rb.check(x["counts"].keys()==x["expanded"].keys() and all(n>0 for n in x["counts"].values()),
                     "type counts")
            rows[str(i)]=[x["member_digest"],x["source"]]
            validated+=x["manifest_verified"] or 0
        out[tag]=dict(files=len(records),bytes=sum(v[1] for v in records.values()),
                      sources=dict(versions),types=dict(types),expanded=dict(expanded),seals=rows,
                      catalogued_members_verified_at_least=validated)
    return dict(assets=sum(r["files"] for r in out.values()),bytes=sum(r["bytes"] for r in out.values()),
                regular_entries=sum(sum(r["types"].values()) for r in out.values()),by_source=dict(all_sources),
                expanded=sum(sum(r["expanded"].values()) for r in out.values()),releases=out)


if __name__=="__main__":
    work()
