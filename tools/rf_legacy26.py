"""Read-only summary of P08 source receipts. The D57 roots may be mounted anywhere."""
from pathlib import Path
import collections
import hashlib
import json
import sys

SOURCES = "b0d509a99f07 cb4921852235 569d3f8ca149 c6c4089bb73d 759f54b8b45e 2aaa54f9ab4d 0a2ca64c33fc ba9bb6b53a8a 101c92a4f024 5ff77da41988 3ae68421af29".split()


def inventory(base):
    out={}
    for c in SOURCES:
        root=base/("MCP-RL-p04-"+c)/"work/p04"
        ledger={}
        for f in root.glob("P08*/status.json"):
            ledger.update(json.loads(f.read_bytes())["tasks"])
        if c==SOURCES[-1]:
            v3=root/"P08-v3-study"
            releases=json.loads((v3/"complete.json").read_bytes())["releases"]
            for file in (v3/"accepted").glob("*.json"):
                z=json.loads(file.read_bytes())
                ledger[z["id"]]=dict(result=z["result"],assets=releases[file.stem])
        ids={}
        for f in sorted(root.glob("P04-dev-P8-*/result.json")):
            k=f.parent.name
            raw=f.read_bytes()
            row=json.loads(raw)
            assert row["id"]==k and row["source"].startswith(c)
            assert (root/(k+".issued")).read_text().strip()==row["source"]
            info=dict(status=row["status"],raw_sha256=hashlib.sha256(raw).hexdigest(),raw_bytes=len(raw))
            if k in ledger:
                item=ledger[k]
                assert item["result"]==info["raw_sha256"]
                info["ledger_ids"]=item["assets"]
                if "bytes" in item:
                    info["ledger_bytes"]=item["bytes"]
            if "-e-" in k:
                info.update(seed=row["seed"],panel=row["panel"],arm=row["arm"],
                            strict=row["stops"]["exchange_joint"],fall_stop=row["stops"]["fall"],
                            stops=row["stops"]["n"],checkpoint=row["checkpoint"])
            if row["status"] in ("probe","trained") and "policy_decisions" in row:
                info.update({j:row[j] for j in ("seed","arm","elapsed_s","policy_decisions","update")})
            if "-speed-check-" in k:
                info.update(production=row["production"],checks=row.get("checks"),physics_pass=row.get("physics_pass"))
            if "-r-" in k:
                info.update(valid_pairs=row["valid_pairs"],replica_gate=row["replica_gate"])
            if "-dyn-" in k:
                info.update(replica_gate=row["replica_gate"])
            ids[k]=info
        assert len(ids)>0
        out["p04-dev-"+c]=ids
    return out


def combine(records, remote):
    result={}
    for tag,rows in records.items():
        items=remote[tag]
        assets={a["name"]:a for a in items if a["state"]=="uploaded"}
        assert len(rows)==len(assets)
        for k,r in rows.items():
            g=assets[k+"-0000.tar"]
            assert g["digest"].startswith("sha256:") and g["size"]>0
            if "ledger_ids" in r:
                assert r["ledger_ids"]==[g["id"]]
            if "ledger_bytes" in r:
                assert r["ledger_bytes"]==g["size"]
            r.update(asset_id=g["id"],tar_bytes=g["size"],tar_sha256=g["digest"][7:])
        result[tag]=dict(rows=rows,uploaded=len(rows),bytes=sum(x["tar_bytes"] for x in rows.values()),
                         ledger=sum("ledger_ids" in r for r in rows.values()),
                         status=dict(collections.Counter(r["status"] for r in rows.values())),
                         excluded=[a for a in items if a["state"]!="uploaded"])
    return result


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("verification requires assertions")
    print(json.dumps(inventory(Path(sys.argv[1])),sort_keys=True))
