"""D54-only Release transfer and verified reclamation for the registered Go2 run."""
import argparse
import datetime as dt
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import tarfile
import time
import zipfile

import requests

REPO="kaiwen123-yang/RoboFidelity"
TAG="rf-behavior-20261218"
RID=487974694
DESIGN="3d4975e6049486cb489a33e94afdaffe4964dff157a88d27e4c0a19da79234eb"
API=f"https://api.github.com/repos/{REPO}/releases/{RID}"
UPLOAD=f"https://uploads.github.com/repos/{REPO}/releases/{RID}/assets"
DOWNLOAD=f"https://github.com/{REPO}/releases/download/{TAG}/"
TOKEN=Path.home()/".config/robofidelity/behave18-gh7"
TZ=dt.timezone(dt.timedelta(hours=8))
MIB=1024**2
RETAIN={"c01-high","c01-N_event"}
CHUNKS=tuple(range(64,513,64))


def now():
    return dt.datetime.now(TZ).isoformat(timespec="seconds")


def say(*args):
    print(now(),*args,flush=True)


def require(ok,reason):
    if not ok:raise ValueError(reason)


def digest(f):
    h=hashlib.sha256()
    with open(f,"rb") as src:
        for part in iter(lambda:src.read(MIB),b""):h.update(part)
    return h.hexdigest()


def read(f):
    return json.loads(f.read_bytes())


def save(f,data):
    temp=f.with_name(f.name+".new")
    with temp.open("w",encoding="utf-8") as out:
        json.dump(data,out,sort_keys=True,allow_nan=False)
        out.write("\n");out.flush();os.fsync(out.fileno())
    temp.replace(f)


def regular(base,f):
    require(f.is_relative_to(base) and f.resolve(strict=True)==f,"unexpected path")
    s=f.lstat()
    require(stat.S_ISREG(s.st_mode) and s.st_nlink==1,"unexpected type or links")
    return s


def dedicated_token():
    if not TOKEN.exists():return None
    st=regular(TOKEN.parent,TOKEN)
    require(st.st_uid==os.getuid() and st.st_mode&0o077==0,"token file permissions")
    t=TOKEN.read_text().strip()
    require(re.fullmatch(r"github_pat_[A-Za-z0-9_]{40,240}",t),"token format")
    return t


class Release:
    def __init__(self):
        self.assets={}
        self.auth=None
        self.send_s=0.0
        self.session=requests.Session()
        self.session.headers.update({"User-Agent":"RoboFidelity-archive","Accept":"application/vnd.github+json"})

    def call(self,method,url,**kwargs):
        require(url==UPLOAD or url==API or url.startswith(API+"/assets") or
                (method=="GET" and re.fullmatch(f"https://api.github.com/repos/{REPO}/releases/assets/[0-9]+",url)),"fixed endpoint")
        headers=dict(kwargs.pop("headers",{}))
        if self.auth:headers["Authorization"]="Bearer "+self.auth
        r=self.session.request(method,url,headers=headers,timeout=(15,600),allow_redirects=False,**kwargs)
        if r.status_code==401 and self.auth and self.auth==dedicated_token() and dt.datetime.now(TZ).date()>=dt.date(2026,12,26):
            TOKEN.unlink()
            self.auth=None
            say("expired credential removed, pending work retained")
        if r.status_code not in (200,201):
            raise RuntimeError("GitHub "+method+" HTTP "+str(r.status_code))
        return r.json()

    def refresh(self):
        self.auth=dedicated_token()
        entry=self.call("GET",API)
        require(entry["id"]==RID and entry["tag_name"]==TAG and not entry["draft"]
                and entry["url"]==API and entry["upload_url"].split("{")[0]==UPLOAD,"wrong release")
        results={}
        for page in range(1,13):
            batch=self.call("GET",API+"/assets",params={"per_page":100,"page":page})
            for a in batch:
                require(a["name"] not in results,"duplicate release asset")
                results[a["name"]]=a
            if len(batch)<100:break
        else:raise ValueError("release page overflow")
        self.assets=results

    def confirm(self,name,size,sha):
        a=self.assets[name]
        require(a["name"]==name and a["state"]=="uploaded" and a["size"]==size
                and a.get("digest")=="sha256:"+sha and a["browser_download_url"]==DOWNLOAD+name,
                "asset incomplete or different: "+name)
        return dict(id=a["id"],bytes=size,sha256=sha)

    def upload(self,f,name,sha):
        require(re.fullmatch(r"[A-Za-z0-9._-]+",name),"asset name")
        size=f.stat().st_size
        if name not in self.assets:
            require(self.auth,"waiting for scoped authorization")
            say("sending",name,size)
            started=time.monotonic()
            try:
                with f.open("rb") as stream:
                    info=self.call("POST",UPLOAD,params={"name":name},
                                   headers={"Content-Type":"application/octet-stream","Content-Length":str(size)},data=stream)
            finally:
                spent=time.monotonic()-started
                self.send_s+=spent
                say("upload_wall_s",name,round(spent,3))
            require(info["name"]==name and info["id"]>0,"upload response")
            # Obtain a fresh independent listing. Never replace an existing asset on a retry.
            asset_url=f"https://api.github.com/repos/{REPO}/releases/assets/{int(info['id'])}"
            self.assets[name]=self.call("GET",asset_url)
        return self.confirm(name,size,sha)

    def download_check(self,f,name,proof):
        # GitHub's SHA-256 covers every byte. Re-read metadata by asset ID and
        # independently compare three intervals to the file on D54, using TLS.
        url=f"https://api.github.com/repos/{REPO}/releases/assets/{int(proof['id'])}"
        self.assets[name]=self.call("GET",url)
        total=proof["bytes"]
        require(self.confirm(name,total,proof["sha256"])==proof,"remote metadata changed")
        h={"Accept":"application/octet-stream"}
        if self.auth:h["Authorization"]="Bearer "+self.auth
        with self.session.get(url,headers=h,allow_redirects=False,stream=True,timeout=(12,40)) as r:
            dst=r.headers.get("Location","")
            require(r.status_code==302 and dst.startswith("https://release-assets.githubusercontent.com/"),
                    "no trusted asset redirect")
        length=min(8192,total)
        starts=sorted({0,(total-length)//2,total-length})
        with requests.Session() as cdn, f.open("rb") as disk:
            cdn.trust_env=False
            for start in starts:
                end=start+length-1
                rg=f"{start}-{end}"
                with cdn.get(dst,headers={"Range":"bytes="+rg,"Accept-Encoding":"identity"},
                             stream=True,timeout=(12,35),allow_redirects=False) as reply:
                    require(reply.status_code==206 and reply.headers.get("Content-Range")==f"bytes {rg}/{total}",
                            "unverified range: "+name+" http "+str(reply.status_code))
                    disk.seek(start)
                    require(reply.raw.read(length+1)==disk.read(length),"byte mismatch: "+name)
        return dict(method="github-sha256-and-byte-ranges",offsets=starts,length=length)


class Shipment:
    def __init__(self,base):
        self.b=base
        require(base.name=="behave18" and digest(base/"design.json")==DESIGN,"campaign binding")
        self.plan=read(base/"design.json")
        self.out=base/"shipping"
        self.out.mkdir(mode=0o700,exist_ok=True)
        require(self.out.resolve()==self.out,"receipt directory")
        self.lock=(self.out/"writer.lock").open("a")
        fcntl.flock(self.lock,fcntl.LOCK_NB|fcntl.LOCK_EX)
        self.release=Release()
        self.ledger=self.out/"verified.json"
        self.db=read(self.ledger) if self.ledger.exists() else dict(design=DESIGN,assets={},waves={},cleaned={})
        require(self.db["design"]==DESIGN,"old ledger")
        self.prior_send=self.db.get("upload_wall_s",0.)
        for k,row in self.db["cleaned"].items():
            if row["state"]=="prepared" and not (self.b/k).exists():
                row["state"]="unlinked"
        self.last_error=None

    def checkpoint(self):
        self.db["upload_wall_s"]=self.prior_send+self.release.send_s
        save(self.ledger,self.db)

    def asset(self,f,name=None,expected=None,download=False):
        name=name or f.name
        previous=self.db["assets"].get(name)
        if not f.exists() and previous and self.rel(f) in self.db["cleaned"]:
            require(previous["downloaded"] and previous["sha256"]==expected,"missing unverified file")
            result=self.release.confirm(name,previous["bytes"],expected)
            require(previous["id"]==result["id"],"changed remote asset")
            return previous
        regular(self.b,f)
        sha=digest(f)
        require(not expected or sha==expected,"local digest: "+name)
        proof=self.release.upload(f,name,sha)
        if previous:
            require(all(previous[k]==v for k,v in proof.items()),"changed asset: "+name)
            if previous["downloaded"] or not download:
                if "verification" not in previous:
                    previous["verification"]=dict(method="full-readback" if previous["downloaded"] else "github-sha256")
                return previous
        verification=self.release.download_check(f,name,proof) if download else {"method":"github-sha256"}
        proof.update(verified=now(),downloaded=download,verification=verification)
        self.db["assets"][name]=proof
        self.checkpoint()
        say("verified",name,proof["bytes"],"readback" if download else "digest")
        return proof

    def rel(self,f):
        return str(f.relative_to(self.b))

    def remove(self,targets,cover):
        # Targets have explicit names and expected content, and a remotely re-read archive.
        proof=self.db['assets'][cover]
        require(proof["downloaded"] and self.release.confirm(cover,proof['bytes'],proof['sha256'])['id']==proof['id'],
                "not backed by release")
        before=shutil.disk_usage(self.b).free
        pending=[]
        for f,sha in targets:
            k=self.rel(f)
            if k in self.db["cleaned"] and not f.exists():continue
            st=regular(self.b,f)
            require(digest(f)==sha and (self.b/f.relative_to(self.b)).resolve()==f,"file changed: "+k)
            pending.append((f,st,k,sha))
        if not pending:return
        for f,st,k,sha in pending:
            self.db["cleaned"][k]=dict(sha256=sha,bytes=st.st_size,asset=cover,at=now(),state="prepared")
        self.checkpoint()
        for f,st,k,sha in pending:
            cur=regular(self.b,f)
            require((cur.st_dev,cur.st_ino,cur.st_size,cur.st_mtime_ns)==
                    (st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns),"changed during cleanup")
            f.unlink()
            self.db["cleaned"][k]["state"]="unlinked"
        self.checkpoint()
        say("reclaimed",cover,"files",len(pending),"logical",sum(s.st_size for _,s,_,_ in pending),
            "free_delta",shutil.disk_usage(self.b).free-before)

    def check_forecast(self,w):
        f=self.b/"run"/w/"forecast-384.json"
        if not f.exists():return
        x=read(f)
        require(x["step"]==384 and 384<=x["at_update"]<512 and x["model"]==self.plan["forecast"]
                and set(x["rows"])==set(map(str,self.plan["waves"][w]["seeds"])),"forecast mismatch")
        self.asset(f,w+"-forecast384.json")

    def closed(self,w):
        return all((self.b/k).is_file() for k in [f"analysis/{w}.json",f"review/{w}.json",
            f"records/{w}.json",f"bundles/{w}-eval.json",*(f"checks/{w}-probe{u}.json" for u in (128,384))])

    def training(self,w,r):
        p=self.b/"run"/w
        desc=r["archive"];name=w+".tar.zst"
        f=self.b/"bundles"/name
        require(desc["name"]==name and desc["files"]==104,"archive binding")
        if not f.exists() and self.rel(f) in self.db["cleaned"]:
            self.asset(f,expected=desc["sha256"],download=True)
            return
        require(regular(self.b,f).st_size==desc['bytes'] and digest(f)==desc["sha256"],"training size or hash")
        expected={"run.json":r["run"],"complete.json":r["evidence"],"blocks.jsonl":r["blocks"],"masks.bin":r["masks"]}
        for u in (128,256,384,448):
            k=f"forecast-{u}.json"
            require(read(p/k)==r["forecasts"][str(u)],"forecast binding")
            expected[k]=digest(p/k)
        targets=[(p/"masks.bin",r["masks"])]
        for s in map(str,r["seeds"]):
            expected[f"{s}/progress.jsonl"]=r["logs"][s]
            for k in ("start.json","result.json"):expected[f"{s}/{k}"]=digest(p/s/k)
            for u in (1,*CHUNKS):
                k=f"{s}/update-{u:06d}.pt"
                expected[k]=r["learners"][s]["checkpoints"][str(u)]["checkpoint"]
                if u!=512:targets.append((p/k,expected[k]))
        seen=set()
        with subprocess.Popen(["zstd","-qdc","--",str(f)],stdout=subprocess.PIPE) as proc:
            try:
                with tarfile.open(fileobj=proc.stdout,mode="r|") as tar:
                    for member in tar:
                        key=member.name
                        require(member.isfile() and key in expected and key not in seen and member.size<64*MIB,"tar member")
                        require(hashlib.sha256(tar.extractfile(member).read()).hexdigest()==expected[key],"tar payload")
                        seen.add(key)
                while proc.stdout.read(MIB):pass
                require(proc.wait()==0 and len(seen)==104 and seen==set(expected),"incomplete training archive")
            finally:
                if proc.poll() is None:proc.terminate()
        self.asset(f,expected=desc["sha256"],download=True)
        self.asset(self.b/"records"/(w+".json"))
        self.remove(targets,name)
        if w not in RETAIN:self.remove([(f,desc["sha256"])],name)

    def package(self,name):
        f=self.b/"bundles"/(name+".zip")
        meta=read(f.with_suffix(".json"))
        require(meta["name"]==f.name and regular(self.b,f).st_size==meta["bytes"],"bundle size")
        with zipfile.ZipFile(f) as z:
            paths=z.namelist()
            require(len(set(paths))==len(paths)==meta["files"] and all(not k.startswith("/") and ".." not in k
                    for k in paths) and z.testzip() is None,"bad zip")
        return self.asset(f,expected=meta["sha256"],download="-probe" in name)

    def parents(self,w,u,r):
        name=f"{w}-probe{u}"
        original=self.b/"bundles"/(name+".zip")
        base=self.b/"shadow"/f"{w}-{u}"
        report=read(self.b/"checks"/(name+".json"))
        require(report["wave"]==w and report["archive"]==digest(original) and report["step"]==u
                and report["design"]==DESIGN and report["seeds"].keys()==r["learners"].keys(),"probe report")
        archive=self.out/(name+"-parents.zip")
        sources=[];evidence=[]
        with zipfile.ZipFile(original) as z:
            for s in r["seeds"]:
                tag=f"{s}-{u}-1"
                receipt=base/"receipts"/(tag+".json")
                note=base/"evidence"/(tag+".json")
                raw=base/"raw"/(tag+".npz")
                detail=note.with_suffix(".npz")
                c=read(receipt);t=read(note)
                require(c["file"]==t["parent"] and c["checkpoint"]["checkpoint"]==t["snapshot"]==
                        r["learners"][str(s)]["checkpoints"][str(u)]["checkpoint"],"raw parent")
                require(z.read(self.rel(receipt))==receipt.read_bytes() and z.read(self.rel(note))==note.read_bytes()
                        and hashlib.sha256(z.read(self.rel(detail))).hexdigest()==t["file"],"probe coverage")
                sources.append((raw,c["file"]))
                evidence.append((detail,t["file"]))
        if archive.name in self.db["assets"] and self.rel(archive) in self.db["cleaned"] and not archive.exists():
            ref=self.db["assets"][archive.name]
            self.asset(archive,expected=ref["sha256"],download=True)
            return
        if not archive.exists():
            require(self.release.auth,"waiting for scoped authorization")
            require(shutil.disk_usage(self.b).free>512*MIB,"insufficient temporary space")
            part=archive.with_suffix(".partial")
            with zipfile.ZipFile(part,"w",compression=zipfile.ZIP_STORED) as z:
                for f,sha in sources:
                    require(regular(self.b,f).st_size<64*MIB and digest(f)==sha,"unverified input")
                    z.writestr(zipfile.ZipInfo(self.rel(f)),f.read_bytes())
            part.replace(archive)
        with zipfile.ZipFile(archive) as z:
            require(z.namelist()==[self.rel(f) for f,_ in sources],"unexpected parent paths")
            for f,h in sources:
                require(hashlib.sha256(z.read(self.rel(f))).hexdigest()==h,"raw archive content")
        proof=self.asset(archive,download=True)
        self.remove(sources,archive.name)
        self.remove(evidence,original.name)
        self.remove([(archive,proof["sha256"])],archive.name)

    def wave(self,w):
        rfile=self.b/"records"/(w+".json")
        r=read(rfile)
        a=read(self.b/"analysis"/(w+".json"))
        review=read(self.b/"review"/(w+".json"))
        spec=self.plan["waves"][w]
        require(a["train"]==digest(rfile) and r["design"]==DESIGN and r["clock"]["rc"]==0 and
                r["seeds"]==spec["seeds"] and r["method"]==spec["arm"] and r["total_decisions"]==67108864
                and review["wave"]==a["wave"]==w and set(a["scores"])==set(map(str,CHUNKS)),"wave identity")
        for u in CHUNKS:
            timer=self.b/"scores"/f"{w}-{u}.time"
            require(a["scores"][str(u)]["timer"]==digest(timer) and read(timer)["rc"]==0 and
                    read(timer)["score"]==digest(timer.with_suffix(".json")),"incomplete scoring")
        self.check_forecast(w)
        self.package(w+"-eval")
        for u in (128,384):self.package(f"{w}-probe{u}")
        self.training(w,r)
        for u in (128,384):self.parents(w,u,r)
        self.db["waves"][w]=dict(done=now(),record=digest(rfile),archive_local=w in RETAIN)
        self.report("active")
        say("wave archived",w,"completed",len(self.db["waves"]))

    def process(self):
        release=self.release
        release.refresh()
        root=self.b
        self.asset(root/"design.json",expected=DESIGN)
        self.asset(root/"preflight.json",expected=self.plan["preflight"])
        self.package("behavior-inputs")
        if (root/"shadow/complete.json").exists():self.asset(root/"shadow/complete.json","shadow-complete.json")
        for w in self.plan["waves"]:
            if (root/"run"/w/"forecast-384.json").exists() and (release.auth or w+"-forecast384.json" in release.assets):
                self.check_forecast(w)
        for p in sorted((root/"review").glob("c??.json")):
            if re.fullmatch(r"c0[1-8]",p.stem):self.asset(p)
        if (root/"screen.json").exists():self.asset(root/"screen.json")
        ready=[w for w in self.plan["waves"] if self.closed(w)]
        ready.sort(key=lambda w:(root/"analysis"/(w+".json")).stat().st_mtime)
        for w in ready:
            if w in self.db["waves"]:continue
            if not release.auth and w+"-eval.zip" not in release.assets:continue
            try:self.wave(w)
            except (ValueError,RuntimeError,requests.RequestException,OSError,KeyError,zipfile.BadZipFile,tarfile.TarError) as error:
                self.error(w,error)
                if not release.auth:break
        if (root/"finished.json").exists() and (root/"review/complete.json").exists():
            done=read(root/"finished.json")["waves"]
            end=read(root/"review/complete.json")
            if set(done)==set(end["verified"])==set(self.db["waves"]) and not end.get("missing_probes"):
                self.asset(root/"finished.json");self.asset(root/"review/complete.json")
                release.refresh()
                for name,proof in self.db["assets"].items():
                    require(release.confirm(name,proof["bytes"],proof["sha256"])["id"]==proof["id"],"final release")
                final=self.out/"shipping-index.json"
                if not final.exists():
                    save(final,dict(release=RID,design=DESIGN,assets=self.db["assets"],waves=self.db["waves"],
                        removed=self.db["cleaned"],source=digest(__file__)))
                self.asset(final)
                return True
        return False

    def error(self,unit,err):
        # Do not log authorization headers or redirected download URLs.
        why=str(err)[:150] if type(err) in (ValueError,RuntimeError,KeyError) else type(err).__name__
        say("deferred",unit,why)
        self.last_error=dict(when=now(),unit=unit,why=why)

    def report(self,state):
        self.checkpoint()
        stats=dict(at=now(),state=state,waves=len(self.db["waves"]),assets=len(self.db["assets"]),
                   upload_wall_s=self.db["upload_wall_s"],
                   original_bytes_unlinked=sum(v['bytes'] for k,v in self.db['cleaned'].items()
                                               if v['state']=='unlinked' and not k.startswith('shipping/')),
                   bytes_unlinked=sum(v["bytes"] for v in self.db["cleaned"].values() if v["state"]=="unlinked"),
                   disk_free=shutil.disk_usage(self.b).free,last_error=self.last_error)
        save(self.out/"status.json",stats)
        say("state",state,stats["waves"],stats["assets"],stats["bytes_unlinked"])

    def run(self):
        self.last_error=None
        say("shipping",TAG,"pid",os.getpid(),"source",digest(__file__))
        while True:
            try:
                if not TOKEN.is_file():
                    self.report("waiting for repository credential, files retained")
                    time.sleep(180)
                    continue
                self.last_error=None
                if self.process():
                    self.report("complete")
                    if self.release.auth and dedicated_token()==self.release.auth:
                        TOKEN.unlink()
                        say("removed dedicated token")
                    return
                self.report("active" if self.release.auth else "awaiting scoped authorization")
            except Exception as err:
                self.error("queue",err)
                self.report("retry")
            time.sleep(110 if self.release.auth else 180)



if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory",type=Path)
    args=cli.parse_args()
    require(__debug__ and os.environ.get("CODEX_HOOK")=="0" and os.environ.get("CUDA_VISIBLE_DEVICES")=="-1","CPU only")
    os.umask(0o077)
    Shipment(args.directory.resolve()).run()
