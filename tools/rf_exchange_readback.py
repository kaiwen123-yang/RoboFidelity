"""Re-read the four public CPU archives without writing large local files."""
import hashlib
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
import zipfile
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from robofidelity import exchange22 as spec

API="repos/kaiwen123-yang/RoboFidelity/releases"
ID=492065202


def gh(suffix,*args):
    return subprocess.check_output(["gh","api",API+suffix,*args])


def read(row,order):
    name=row["name"]
    assert name==f"order-{order}.zip" and row["state"]=="uploaded" and 0<row["size"]<67108864
    data=gh("/assets/"+str(row["id"]),"-H","Accept: application/octet-stream")
    sha=hashlib.sha256(data).hexdigest()
    assert len(data)==row["size"] and "sha256:"+sha==row["digest"]
    receipts={}
    with zipfile.ZipFile(BytesIO(data)) as z:
        assert len(z.namelist())==len(set(z.namelist()))==132
        assert all(0<f.file_size<2**21 for f in z.infolist())
        for s in spec.HOLD:
            key=spec.group(s,order)
            group=z.read("cpu/"+key+".json")
            receipts[key]=hashlib.sha256(group).hexdigest()
            r=json.loads(group)
            assert r["order"]==order and r["seed"]==s
            for arm in spec.ARMS:
                x="cpu/"+key+"-"+arm
                branch=z.read(x+".json")
                assert hashlib.sha256(branch).hexdigest()==r["receipts"][arm]
                assert hashlib.sha256(z.read(x+".pt")).hexdigest()==json.loads(branch)["checkpoint"]
    return dict(id=row["id"],bytes=len(data),sha256=sha,method="full-readback",receipts=receipts)


def run(folder):
    index=folder/"readback.json"
    verified=json.loads(index.read_bytes()) if index.exists() else {}
    online={r["name"]:r for r in json.loads(gh(f"/{ID}/assets"))}
    for order in spec.ORDERS:
        name=f"order-{order}.zip"
        if name not in online:continue
        row=online[name]
        if name not in verified:
            verified[name]=read(row,order)
            tmp=index.with_suffix(".partial")
            tmp.write_bytes((json.dumps(verified,sort_keys=True)+"\n").encode())
            tmp.replace(index)
        r=verified[name]
        assert row["state"]=="uploaded" and (r["id"],r["bytes"],"sha256:"+r["sha256"])==(
            row["id"],row["size"],row["digest"])
        print(name,r["id"],r["bytes"],r["sha256"],flush=True)
    final=folder/"complete.json"
    if final.exists():
        assert len(verified)==4
        assert {k:h for r in verified.values() for k,h in r["receipts"].items()}==json.loads(final.read_bytes())["receipts"]
    extra=folder/"single-receipt.json"
    if extra.exists():
        row=json.loads(extra.read_bytes())
        remote=online[row["name"]]
        assert (row["id"],row["bytes"],"sha256:"+row["sha256"])==(remote["id"],remote["size"],remote["digest"])
        record=folder/"single-readback.json"
        if not record.exists():
            raw=gh("/assets/"+str(row["id"]),"-H","Accept: application/octet-stream")
            assert len(raw)==row["bytes"] and hashlib.sha256(raw).hexdigest()==row["sha256"]
            with zipfile.ZipFile(BytesIO(raw)) as z:
                assert len(z.namelist())==len(row["members"])==19 and all(0<f.file_size<2**21 for f in z.infolist())
                for name,h in row["members"].items():
                    assert hashlib.sha256(z.read(name)).hexdigest()==h
            with record.open("x",encoding="utf8",newline="\n") as f:
                print(json.dumps(dict(method="full-readback",id=row["id"],sha256=row["sha256"],members=19)),file=f)
        assert json.loads(record.read_bytes())["sha256"]==row["sha256"]
        print(row["name"],row["id"],row["bytes"],row["sha256"])


if __name__=="__main__":
    if not __debug__:raise ValueError("assertions required")
    run(ROOT/"data/study22")
