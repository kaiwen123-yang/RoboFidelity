"""Optional independent CPU check of original 8013 checkpoint bytes.

Read either local published tar files or the framed stdin produced by --stream.
No upload, extraction, GPU, training or remote Python. Verified snapshots only.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tarfile

from long_results import ARMS, CP, FIELDS, ROOT, OUT, audit, read, verify_stage

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["CODEX_HOOK"] = "0"


def stream(paths, stage):
    """Send a fixed list of sealed files from the configured legacy host to stdout."""
    names = []
    for p in paths:
        if not re.fullmatch(r"wave-00/worker-[0-3]/lane-[0-3]-(coupled|peak|swap|band)-8013/update-\d{6}\.pt",p):
            raise ValueError(p)
        names.append(shlex.quote("../P04-dev-P8-v3-"+stage+"/"+p))
    cmd = audit.prefix + '\nfor p in ' + " ".join(names) + r'''; do
    stat -c %s -- "$p"
    cat -- "$p"
done
'''
    host=os.environ["RF_LEGACY_SSH_HOST"]
    if not re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9_.-]*",host):
        raise ValueError("expected an SSH alias")
    subprocess.run(["ssh","-T","-o","BatchMode=yes","-o","ConnectTimeout=12",host,
                    "export CODEX_HOOK=0; bash -s"],input=cmd.encode(),check=True)


def stdin_blocks(paths):
    for name in paths:
        size=int(sys.stdin.buffer.readline())
        if not 0<size<10_000_000:
            raise ValueError("unexpected checkpoint size")
        data=sys.stdin.buffer.read(size)
        if len(data)!=size:
            raise EOFError(name)
        yield name,data
    if sys.stdin.buffer.read(1):
        raise ValueError("unexpected trailing data")


def archive_blocks(paths, folder, info, results):
    remaining=set(paths)
    progress={r["path"]+"/progress.jsonl":r for r in results["records"]}
    for asset in info["assets"]:
        p=folder/asset["name"]
        h=hashlib.sha256()
        with p.open("rb") as f:
            for b in iter(lambda:f.read(1<<20),b""):
                h.update(b)
        assert p.stat().st_size==asset["size"] and h.hexdigest()==asset["sha256"]
        with tarfile.open(p, mode="r:*") as arc:
            for member in arc:
                short="/".join(member.name.split("/")[-4:])
                if short in progress:
                    assert member.isfile() and 0<member.size<5_000_000
                    log=arc.extractfile(member).read()
                    assert audit.sha(log)==results["files"][short]
                    rows=[json.loads(line) for line in log.splitlines()]
                    assert len(rows)==512 and audit.loghash(rows)==progress[short]["state"]["log"]
                    del progress[short]
                if short in paths:
                    assert short in remaining and member.isfile() and 0<member.size<10_000_000
                    remaining.remove(short)
                    yield short,arc.extractfile(member).read()
    assert not remaining and not progress


def main():
    if not __debug__:
        raise RuntimeError("assertions required")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("reference","long-F","long-A"))
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--tar-dir",type=Path)
    mode.add_argument("--stream",action="store_true",help="Requires RF_LEGACY_SSH_HOST; binary output")
    mode.add_argument("--stdin",action="store_true")
    parser.add_argument("--save",action="store_true",help="Save only derived checks, never model files")
    args=parser.parse_args()
    results,info=verify_stage(args.stage)
    paths={r["path"]+f"/update-{cp:06d}.pt":(r,cp)
           for r in results["records"] if r["seed"]==8013 for cp in CP}
    assert len(paths)==len(ARMS)*len(CP)
    if args.stream:
        stream(paths,args.stage)
        return
    import torch
    sys.path.insert(0,str(ROOT/"scripts"))
    from p08.v3_worker import digest
    torch.set_num_threads(1)
    data=stdin_blocks(paths) if args.stdin else archive_blocks(paths,args.tar_dir,info,results)
    proofs={}
    nbytes=0
    meta=set()
    drivers=set()
    for path,block in data:
        row,cp=paths[path]
        file_hash=audit.sha(block)
        assert results["files"][path]==file_hash
        state=torch.load(io.BytesIO(block),map_location="cpu",weights_only=True)
        assert state["seed"]==8013 and state["update"]==cp and state["protocol"]["P08_treatment"]==row["arm"]
        assert state["source_files"]["source"]==audit.source
        assert state["initial_sha256"]==row["state"]["initial"] and state["schedule_sha256"]==row["state"]["schedule"]
        assert len(state["optimizer"]["state"])==17
        assert all(int(v["step"])==32*cp for v in state["optimizer"]["state"].values())
        digests={k:digest(state[k]) for k in FIELDS}
        assert digests==row["state"]["states"][str(cp)]
        if cp==512:
            h=hashlib.sha256()
            for name,x in sorted(state["actor"].items()):
                h.update(name.encode())
                h.update(x.contiguous().numpy().tobytes())
            assert h.hexdigest()==row["actor_hash"] and file_hash==row["final_sha"]
        drivers.add(state["driver"])
        meta.update(set(state)-set(FIELDS))
        nbytes+=len(block)
        proofs[path]=dict(file_sha256=file_hash,typed_group_digest=audit.typed(digests),bytes=len(block))
    assert len(proofs)==36
    out=dict(stage=args.stage,seed=8013,files=len(proofs),bytes=nbytes,fields=len(proofs)*len(FIELDS),
             checkpoint_steps=CP,verified_fields=FIELDS,driver_hashes=sorted(drivers),
             other_keys=sorted(meta),sources=proofs,reader_torch=str(torch.__version__),
             device="cpu", weights_only=True)
    if args.save:
        with (OUT/(args.stage+".weights.json")).open("x",encoding="utf-8",newline="\n") as f:
            json.dump(out,f,indent=2,sort_keys=True)
            f.write("\n")
    print({k:v for k,v in out.items() if k!="sources"})


if __name__=="__main__":
    main()
