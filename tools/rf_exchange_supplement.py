"""One additional archive for the eight missing counterfactuals, independent of the four orders."""
from pathlib import Path
from unittest.mock import patch
import hashlib
import io
import os
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools"),str(ROOT/"scripts")]
from tools.rf_world_state import load,save,check,digest
from tools import rf_exchange_ship as writer,rf_exchange_single as single

PLAN="edd2bfb80017d788fe13102895b01a6695ded10af282f0664bd2ece5a4460398"


def ship(root):
    check(root.resolve(strict=True)==root==Path("/root/autodl-tmp/robofidelity-20261217/study22"),"root")
    cfg=load(root/"single-plan.json")
    check(digest(root/"single-plan.json")==PLAN and single.design(root)==cfg,"source")
    check(single.examine(root,cfg)==load(root/"results/single.json"),"outcome")
    names=["single-plan.json","results/support.json","results/single.json"]
    names.extend("cpu/"+x+suffix for x in sorted(cfg["tasks"]) for suffix in (".json",".pt"))
    hashes={}
    body=io.BytesIO()
    with zipfile.ZipFile(body,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=2) as z:
        for name in names:
            path=root/name
            check(writer.ship.regular(root,path).st_size<2**21,"member")
            raw=path.read_bytes()
            hashes[name]=hashlib.sha256(raw).hexdigest()
            # Fix timestamps so retries do not require a second asset or a local zip.
            info=zipfile.ZipInfo(name,date_time=(2026,12,22,0,0,0))
            z.writestr(info,raw,compress_type=zipfile.ZIP_DEFLATED,compresslevel=2)
    with zipfile.ZipFile(body) as z:
        check(z.namelist()==names and all(hashlib.sha256(z.read(n)).hexdigest()==h
                                        for n,h in hashes.items()),"package")
    fn=root/"upload/single-support.zip"
    sha=hashlib.sha256(body.getvalue()).hexdigest()
    if not fn.exists():
        with fn.open("xb") as stream:stream.write(body.getvalue())
    check(digest(fn)==sha,"archive changed")
    with patch.multiple(writer.ship,TAG=writer.TAG,RID=writer.RID,API=writer.API,UPLOAD=writer.UPLOAD,
                        DOWNLOAD=writer.DOWNLOAD):
        release=writer.Release()
        release.refresh()
        proof=release.upload(fn,fn.name,sha)
        method=release.download_check(fn,fn.name,proof)
    doc=dict(tag=writer.TAG,name=fn.name,verification=method,**proof,members=hashes)
    path=root/"results/single-receipt.json"
    if not path.exists():save(path,doc)
    check(load(path)==doc,"receipt drift")
    print(fn.name,proof)


if __name__=="__main__":
    check(__debug__ and os.getenv("CODEX_HOOK")=="0" and os.getenv("CUDA_VISIBLE_DEVICES")=="-1","CPU")
    os.umask(0o077)
    ship(Path(sys.argv[1]))
