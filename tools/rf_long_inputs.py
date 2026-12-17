"""Verify and stage six pairs of frozen Go2 coupled checkpoints. Local CPU only."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import tarfile
import time
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"local/rf_long_eval"
TABLE = ROOT/"data/rf_long_eval/inputs.json"
SEEDS = tuple(range(8011, 8017))
TRAIN = "cb492185223528d1cd6bb95f3f61f1c129f7e9f2"
BASE = "https://github.com/kaiwen123-yang/MCP-RL/releases/download/"
# Release metadata checked with gh api for tag p04-dev-cb4921852235.
ASSETS = {
    8011: (885143060,"9cb70bf1f73852c78b1f68c4780260bcf0f302405200f7f6eae1996e092a987e"),
    8012: (886530987,"a5920c670306b0c07f30ac380b6adce8378eb7716f2b93db7e4d866363bfd377"),
    8013: (888128965,"6e0c7271ac50f7c1a28629f26fe61c68b740f8aafe560a05ef77ee9af04fe39a"),
    8014: (888718373,"3c7fdb7540181c50f1df07b34ad454187cf600a6f8538c4d1ec09c1cadb29ccd"),
    8015: (889221491,"f935451456e19e3b93a2c08ddf46733d9fa162b77ef939d79a47062c603cdb67"),
    8016: (889274330,"4267a85e485523c6adc80d2c84fa01731df382c8740b4b8cb4185156fc70d32d"),
}
# 8011 and 8013 are pinned in acceleration_v2/weights.json and historical-starts.
# Other checkpoint hashes come from result.json in the verified stock tar files.
STOCK = {
    8011:"4eee09d183298b89e9e1b0068e19bbb6e7c44fe2e7aaad146e7706684fb6bd78",
    8012:"6a66fd10112503d75895eeb733990d2ef118bbe676c005e375e862f882c27ed0",
    8013:"7e48cd93d3a69d062fe8a1560642733d78e9981c29839e2d03530b22a15d2b6f",
    8014:"2f87a1d0e07ae6674eb182b1d38669e6dab5173d5c49dbf06d7743ec5357e9d8",
    8015:"b0cdebc41c3a2b25529fc3e8cedda982b059c53402159c05201bbdba618a175b",
    8016:"ea1514ee80a28c5c15075122c0f2ca5ca731bab62e5c02ff92407bccdb617cda",
}
LEARNING = ("https://github.com/kaiwen123-yang/MCP-RL/blob/"
            "d3ffca81b7d596adde889909c1f026274239de71/results/terrain_memory/p08/"
            "iros_review/evidence/learning.csv")
ACTOR = {
    8011:"af83f80fcf042c3ca9db63d5708115c629dbb3d14f2677ef72d26aa820505840",
    8012:"de8bb107c8c502ffab5ce3d48ca57384b43ef32e49a723ce20d240203f6d9228",
    8013:"26d72049556838f7b8d7a827b12ae5d86f57cc614024a59f917fbe0490d8d692",
    8014:"81b3b3b1b1f6ea56dff0311fafb15ca214efa9eda5819f83defeeb90480633a0",
    8015:"ea0ecd745243f024cc3cf33a02bc715e0289bdd3be1161ba55c7b6457bfdb440",
    8016:"52390fbc250f2a6d02b471c112d873a8b8dc80b375d4df586fc4e96aa9060365",
}


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(file):
    return json.loads((ROOT/file).read_bytes())


def digest(data):
    return sha256(data).hexdigest()


def fetch(url, size, start=0, length=None):
    check(url.startswith(BASE), "unexpected archive host")
    end = start+length-1 if length else size-1
    headers = {"Accept-Encoding":"identity"}
    if length:
        headers["Range"] = f"bytes={start}-{end}"
    for i in range(5):
        try:
            with urlopen(Request(url, headers=headers), timeout=30) as r:
                if length:
                    check(r.status == 206 and r.headers["Content-Range"] == f"bytes {start}-{end}/{size}",
                          "bad range")
                data = r.read(end-start+2)
                check(len(data)==end-start+1, "incomplete asset")
                return data
        except (OSError, ValueError) as exc:
            print("retry",url.split("/")[-1],i+1,type(exc).__name__,flush=True)
            if i==4:
                raise
            time.sleep(i+1)


def stage(name, data, sha):
    dest = OUT/name
    check(0<len(data)<1000000 and digest(data)==sha, name)
    if not dest.exists():
        with dest.open("xb") as f:
            f.write(data)
    check(digest(dest.read_bytes())==sha, name)
    print("verified",name,flush=True)


def stock(seed):
    aid, archive_sha = ASSETS[seed]
    job = f"P04-dev-P8-fit-coupled-{seed}"
    filename = job+"-0000.tar"
    url = BASE+"p04-dev-"+TRAIN[:12]+"/"+filename
    base = f"MCP-RL-p04-{TRAIN[:12]}/work/p04/{job}/"
    name = f"stock-{seed}.pt"
    if (OUT/name).exists():
        data = (OUT/name).read_bytes()
        sha = STOCK[seed]
    elif seed==8011 and (ROOT/"assets/go2/review2/coupled.pt").exists():
        data = (ROOT/"assets/go2/review2/coupled.pt").read_bytes()
        sha = read("results/terrain_memory/p08/acceleration_v2/weights.json")["coupled"]["sha256"]
    elif seed==8013 and (ROOT/"local/restart/stock.pt").exists():
        data = (ROOT/"local/restart/stock.pt").read_bytes()
        sha = read("data/v3_long/control/historical-starts.json")["coupled"]["checkpoint"]
    else:
        archive = fetch(url,7700480)
        check(digest(archive)==archive_sha,filename)
        with tarfile.open(fileobj=io.BytesIO(archive),mode="r:") as tar:
            result = json.loads(tar.extractfile(base+"result.json").read())
            check(result["source"]==TRAIN and result["id"]==job and result["actual_arm"]=="coupled",job)
            data = tar.extractfile(base+"update-000512.pt").read()
            sha = result["checkpoint"]["sha256"]
    check(sha==STOCK[seed],name)
    stage(name,data,sha)
    return dict(seed=seed,train="stock",file=name,source=TRAIN,asset_id=aid,url=url,
                size=7700480,archive_sha256=archive_sha,member=base+"update-000512.pt",
                checkpoint_sha256=sha)


def ledger(asset):
    n = 262144
    blob = fetch(asset["url"],asset["size"],asset["size"]-n,n)
    for offset in range(0,n,512):
        if blob[offset:offset+13] != b"members.json\0":
            continue
        info = tarfile.TarInfo.frombuf(blob[offset:offset+512],"utf8","strict")
        rows = json.loads(blob[offset+512:offset+512+info.size])
        return rows,asset["size"]-n+offset
    raise ValueError("missing tar member ledger")


def fixed_inputs():
    asset, = read("data/v3_long/long-F.audit.json")["assets"]
    history = read("data/v3_long/long-F.json")
    records = {r["seed"]:r for r in history["records"] if r["arm"]=="coupled"}
    check(sorted(records)==list(SEEDS),"missing long-F anchors")
    needs = any(not (OUT/f"fixed-{seed}.pt").exists() for seed in SEEDS)
    index = {}
    if needs:
        # This release is an uncompressed PAX tar, with a trailing member
        # ledger. Trust file bytes only after checking the pinned record hash.
        rows, end = ledger(asset)
        start = 0
        for row in rows:
            start += 512 + (1024 if len(row["path"])>100 else 0)
            index[row["path"]] = (start,row["bytes"],row["sha256"])
            start += ((row["bytes"]+511)//512)*512
        check(start==end and len(rows)==len(index),"unsupported member layout")

    def take(seed):
        record = records[seed]
        path = record["path"]+"/update-000512.pt"
        member = f"MCP-RL-p04-{history['source'][:12]}/work/p04/{history['id']}/"+path
        name = f"fixed-{seed}.pt"
        local = OUT/name
        sha = history["files"][path]
        check(sha==record["final_sha"],path)
        if local.exists():
            data = local.read_bytes()
        else:
            pos,size,expected = index[member]
            check(expected==sha and 0<size<1000000,member)
            data = fetch(asset["url"],asset["size"],pos,size)
        stage(name,data,sha)
        return dict(seed=seed,train="fixed",file=name,source=history["source"],
                    asset_id=asset["id"],url=asset["url"],size=asset["size"],
                    archive_sha256=asset["sha256"],member=member,checkpoint_sha256=sha)
    with ThreadPoolExecutor(max_workers=4) as pool:
        return list(pool.map(take,SEEDS))


def verified(row, torch):
    filename,seed = row["file"],row["seed"]
    data = (OUT/filename).read_bytes()
    check(digest(data)==row["checkpoint_sha256"],filename)
    state = torch.load(io.BytesIO(data),map_location="cpu",weights_only=True)
    check((state["seed"],state["arm"],state["treatment"],state["update"])==
          (seed,"keep_avg","coupled",512),filename)
    check(state["protocol"]["P08_treatment"]=="coupled" and
          state["source_files"]["source"]==row["source"],filename)
    moments = state["optimizer"]["state"]
    check(len(moments)==17 and all(int(v["step"])==16384 for v in moments.values()),filename)
    h = sha256()
    for name,v in sorted(state["actor"].items()):
        check(torch.isfinite(v).all(),filename)
        h.update(name.encode())
        h.update(v.contiguous().numpy().tobytes())
    return dict(row,name=Path(filename).stem,bytes=len(data),actor=h.hexdigest(),
                checkpoint=row["checkpoint_sha256"],initial=state["initial_sha256"],
                schedule=state["schedule_sha256"],optimizer_steps=16384)


def validate(report):
    history = read("data/v3_long/long-F.json")
    asset, = read("data/v3_long/long-F.audit.json")["assets"]
    records = {r["seed"]:r for r in history["records"] if r["arm"]=="coupled"}
    check((report["schema"],report["arm"],report["update"],report["stock_actor_source"])==
          ("rf.long.inputs.v1","coupled",512,LEARNING),"wrong plan")
    check(len(report["models"])==12,"wrong model count")
    names = set()
    for row in report["models"]:
        seed,label = row["seed"],row["train"]
        check(seed in SEEDS and label in ("stock","fixed"),"unknown model")
        name = f"{label}-{seed}"
        check(row["file"]==name+".pt" and row["name"]==name and name not in names,name)
        names.add(name)
        record = records[seed]
        check(row["initial"]==record["state"]["initial"] and
              row["schedule"]==record["state"]["schedule"] and row["optimizer_steps"]==16384,name)
        if label=="stock":
            aid,archive = ASSETS[seed]
            job = f"P04-dev-P8-fit-coupled-{seed}"
            url = BASE+"p04-dev-"+TRAIN[:12]+"/"+job+"-0000.tar"
            member = f"MCP-RL-p04-{TRAIN[:12]}/work/p04/{job}/update-000512.pt"
            source,actor,checkpoint,size = TRAIN,ACTOR[seed],STOCK[seed],7700480
            check(row["bytes"]==764875 and actor!=record["actor_hash"],name)
        else:
            aid,archive,url,size = (asset[k] for k in ("id","sha256","url","size"))
            source,actor,checkpoint = history["source"],record["actor_hash"],record["final_sha"]
            path = record["path"]+"/update-000512.pt"
            member = f"MCP-RL-p04-{source[:12]}/work/p04/{history['id']}/"+path
            check(row["bytes"]==765003 and history["files"][path]==checkpoint,name)
        check([row[k] for k in ("source","asset_id","archive_sha256","url","size","member",
                                "actor","checkpoint","checkpoint_sha256")]==
              [source,aid,archive,url,size,member,actor,checkpoint,checkpoint],name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    opts = parser.add_mutually_exclusive_group()
    opts.add_argument("--prepare",action="store_true",help="obtain missing verified weights and compare to manifest")
    opts.add_argument("--save",action="store_true",help="initial preparation and new manifest only")
    args = parser.parse_args()
    if not args.prepare and not args.save:
        validate(read(TABLE))
        print("verified twelve checkpoint and Actor identities, no network or model files needed")
        return
    os.environ.update(CUDA_VISIBLE_DEVICES="-1",CODEX_HOOK="0")
    import torch
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True,parents=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        stocks = list(pool.map(stock,SEEDS))
    paired = zip(stocks,fixed_inputs(),strict=True)
    models = [verified(row,torch) for pair in paired for row in pair]
    report = dict(schema="rf.long.inputs.v1",arm="coupled",update=512,models=models,
                  reader="CPU, weights_only=True",stock_actor_source=LEARNING,
                  fixed_actor_source="data/v3_long/long-F.json",
                  archive_verification=(
                      "Archive SHA-256 fields identify published assets. Stock 8011 and 8013 reused pinned "
                      "checkpoints. Four other stock archives were hashed in full. Long-F used HTTP ranges "
                      "and a PAX member ledger, with every checkpoint verified against the frozen result. "
                      "The complete Long-F tar was not fetched or rehashed."))
    validate(report)
    if args.save:
        TABLE.parent.mkdir(parents=True,exist_ok=True)
        with TABLE.open("x",encoding="utf8",newline="\n") as f:
            json.dump(report,f,indent=2,allow_nan=False)
            f.write("\n")
    else:
        check(read(TABLE)==report,"changed input manifest")
    print("verified twelve checkpoint files, Actor weights, paired initialization and schedule")


if __name__=="__main__":
    main()
