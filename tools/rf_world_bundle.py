"""Export verified, allowlisted per-world data. No SSH settings, personal paths or process logs."""
from pathlib import Path
import hashlib
import argparse
import json
import os
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools")]
from tools.rf_world_state import SEEDS,UPDATES,TEST,load,save,key,digest,check


def archive(root,output,files,compressed):
    def validate():
        with zipfile.ZipFile(output) as z:
            check(z.namelist()==files,"members")
            for name in files:
                check(hashlib.sha256(z.read(name)).hexdigest()==digest(root/name),"source")
    if not output.exists():
        part=output.with_suffix(".partial")
        with zipfile.ZipFile(part,"x") as z:
            for name in files:
                path=root/name
                check(path.is_file() and not path.is_symlink(),"missing data")
                z.writestr(zipfile.ZipInfo(name),path.read_bytes(),
                    compress_type=zipfile.ZIP_DEFLATED if compressed else zipfile.ZIP_STORED)
        part.replace(output)
    validate()
    entry=dict(name=output.name,sha256=digest(output),size=output.stat().st_size,files=len(files))
    manifest=output.with_suffix(".json")
    if not manifest.exists():save(manifest,entry)
    check(load(manifest)==entry,"archive mismatch")
    print(entry,flush=True)


def bundle(root,panels,final=False):
    dest=root/"bundles"
    dest.mkdir(exist_ok=True)
    for p in panels:
        for u in UPDATES:
            files=["design.json"]
            for s in SEEDS:
                name=key(s,u,p)
                rec=load(root/"receipts"/(name+".json"))
                data=f"raw/{name}.npz"
                check(rec["file"]==digest(root/data) and rec["design"]==digest(root/"design.json")
                      and not rec["trial"] and rec["warnings"]==0,"invalid raw panel")
                files.extend([data,f"receipts/{name}.json"])
            archive(root,dest/f"worlds-{u}-{p}.zip",files,False)
    if final:
        files=["design.json","models/signed.json"]
        for group,folder,seeds in (("states","receipts",SEEDS),("swaps","swaps",SEEDS),
                                   ("results","results",TEST),("paths","paths",TEST)):
            index=load(root/(group+".json"))
            check(not index["failed"] and len(index["records"])==len(seeds)*8,"unfinished")
            files.append(group+".json")
            for s in seeds:
                for u in UPDATES:
                    for p in (0,1):
                        name=key(s,u,p)
                        path=folder+"/"+name+".json"
                        check(index["records"][name]==digest(root/path),"invalid artifact")
                        files.append(path)
        archive(root,dest/"world-evidence.zip",files,True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("--panels",type=int,choices=(0,1),nargs="*",default=[])
    cli.add_argument("--final",action="store_true")
    args=cli.parse_args()
    bundle(args.root,args.panels,args.final)
