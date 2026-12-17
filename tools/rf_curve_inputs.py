"""Reproduce the 8015 coupled checkpoint set. Range fetches never unpack archives."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import rf_long_inputs as source

DEST = ROOT/"local/rf_curve15"
TABLE = ROOT/"data/rf_curve15/inputs.json"
UPDATES = (1,64,128,192,256,320,384,448,512)
# Path and byte range of each payload from the two release members.json tables.
OFFSETS = {"stock":(803840,765440), "fixed":(69258240,766976)}
STOCK = (
    "66db3d7316a2efcecc93b1c3b7e22fa5167355f854f8874caa47ff62281a912b",
    "38f7243a178014d314991f7fd2cef10e11dd960a52307ad0d435f1be39f0c480",
    "3dbde7f08724ae1173dbc8180d5b5a307bd118969f31e98807033364206aa1f0",
    "e7b1b2e70af7c0b92c34bcb245412f72969954938d32c6ae78e037b10aa800c5",
    "4954f82effe16d873c536e7b5681c3e0b72b9833db2090da97f00e1fa2261bcf",
    "d87813d22869ba979caa88979f4fbdcc1eb7a7324df83368c7e5fba645bac421",
    "70155159796899c0c2116028511118c13b0ee523beb8d95a0e6f118525bc04fd",
    "c34c53209ac9bb9e1d1c7c9e40aaf2f4217a57684197870efd20b9e6f035dcd1",
    source.STOCK[8015],
)


def sources():
    evidence = source.read(source.TABLE)
    source.validate(evidence)
    return {m["train"]:m for m in evidence["models"] if m["seed"]==8015}


def entries(label):
    final = sources()[label]
    first, stride = OFFSETS[label]
    files = source.read("data/v3_long/long-F.json")["files"]
    for i,n in enumerate(UPDATES):
        member = final["member"].replace("update-000512.pt", f"update-{n:06d}.pt")
        digest = STOCK[i] if label=="stock" else files[member[member.index("wave-00/"):]]
        yield dict(name=f"{label}-{n}",train=label,seed=8015,update=n,file=f"{label}-{n}.pt",
                   member=member,offset=first+i*stride,checkpoint=digest,optimizer_steps=n*32,
                   **{k:final[k] for k in ("url","asset_id","archive_sha256","size","bytes","initial",
                                          "schedule","source")})


def fetch(label):
    rows = list(entries(label))
    final = source.OUT/f"{label}-8015.pt"
    missing = []
    for item in rows:
        path = DEST/item["file"]
        if item["update"]==512 and final.exists() and not path.exists():
            source.check(source.digest(final.read_bytes())==item["checkpoint"],str(final))
            try:
                os.link(final,path)
            except OSError:
                with path.open("xb") as f:
                    f.write(final.read_bytes())
        if not path.exists():
            missing.append(item)
    # Consecutive checkpoints share a single HTTP request. Skip cached weights.
    groups = []
    for item in missing:
        if not groups or item["offset"]-groups[-1][-1]["offset"]!=OFFSETS[label][1]:
            groups.append([])
        groups[-1].append(item)
    for group in groups:
        first = group[0]
        start = first["offset"]
        length = group[-1]["offset"]-start+group[-1]["bytes"]
        data = source.fetch(first["url"], first["size"], start, length)
        for item in group:
            pos = item["offset"]-start
            block = data[pos:pos+item["bytes"]]
            source.check(source.digest(block)==item["checkpoint"],item["name"])
            with (DEST/item["file"]).open("xb") as f:
                f.write(block)
    for item in rows:
        source.check(source.digest((DEST/item["file"]).read_bytes())==item["checkpoint"],item["name"])
        print("verified",item["name"],flush=True)
    return rows


def collect():
    DEST.mkdir(exist_ok=True,parents=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        return [row for part in pool.map(fetch, ("fixed","stock")) for row in part]


def inspect_actor(root, row, torch):
    path = root / row["file"]
    data = path.read_bytes()
    source.check(len(data)==row["bytes"] and source.digest(data)==row["checkpoint"], str(path))
    s = torch.load(io.BytesIO(data),map_location="cpu",weights_only=True)
    source.check((s["seed"],s["update"],s["arm"],s["treatment"],s["protocol"]["P08_treatment"])==
                 (8015,row["update"],"keep_avg","coupled","coupled"),row["name"])
    source.check((s["initial_sha256"],s["schedule_sha256"],s["source_files"]["source"])==
                 (row["initial"],row["schedule"],row["source"]),row["name"])
    moments = s["optimizer"]["state"]
    source.check(len(moments)==17 and all(int(m["step"])==row["optimizer_steps"] for m in moments.values()),
                 "Adam step mismatch")
    digest = sha256()
    for key,v in sorted(s["actor"].items()):
        source.check(torch.isfinite(v).all(),"nonfinite actor")
        digest.update(key.encode())
        digest.update(v.contiguous().numpy().tobytes())
    return digest.hexdigest(),s


def validate(report):
    exp = [item for k in ("fixed","stock") for item in entries(k)]
    source.check(report["seed"]==8015 and report["arm"]=="coupled" and
                 report["updates"]==list(UPDATES) and len(report["models"])==18, "bad manifest")
    anchors = sources()
    for row,expected in zip(report["models"],exp,strict=True):
        source.check({k:row[k] for k in expected}==expected, expected["name"])
        source.check(len(row["actor"])==64, "bad actor digest")
        if row["update"]==512:
            source.check(row["actor"]==anchors[row["train"]]["actor"],"anchor mismatch")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--save",action="store_true")
    group.add_argument("--prepare",action="store_true")
    args = parser.parse_args()
    if not (args.save or args.prepare):
        validate(source.read(TABLE))
        print("verified 18 input identities")
        return
    os.environ.update(CUDA_VISIBLE_DEVICES="-1",CODEX_HOOK="0")
    sys.path.insert(0,str(ROOT/"scripts"))
    import torch
    from p08.v3_worker import digest
    torch.set_num_threads(1)
    rows = collect()
    record, = [r for r in source.read("data/v3_long/long-F.json")["records"]
               if r["seed"]==8015 and r["arm"]=="coupled"]
    for item in rows:
        actor,state = inspect_actor(DEST,item,torch)
        item["actor"] = actor
        if item["train"]=="fixed":
            fields = record["state"]["states"][str(item["update"])]
            source.check(len(fields)==9 and all(digest(state[k])==v for k,v in fields.items()),
                         "typed V3 state mismatch")
    report = dict(schema="rf.curve15.inputs.v1",seed=8015,arm="coupled",updates=list(UPDATES),
                  models=rows,scope="SHA-256 per checkpoint. Release Range reads for intermediate files, "
                  "512 paired files already verified. PAX member ledger for stock, long-F manifest "
                  "and nine typed state hashes per fixed snapshot. Archive digests are release metadata.")
    validate(report)
    if args.save:
        TABLE.parent.mkdir(parents=True,exist_ok=True)
        with TABLE.open("x",encoding="utf8",newline="\n") as stream:
            json.dump(report,stream,allow_nan=False,indent=2)
            stream.write("\n")
    else:
        source.check(source.read(TABLE)==report,"manifest mismatch")
    print("verified all trained states and 81 fixed checkpoint fields")


if __name__=="__main__":
    main()
