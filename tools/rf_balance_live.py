"""Capture a bounded, read-only progress check for the two Go2 owners."""
from pathlib import Path
import sys
import os
import hashlib
import json
import subprocess
import datetime as dt
import numpy as np


def read(path):
    return json.loads(path.read_bytes())


def blob(data):
    return hashlib.sha256(data).hexdigest()


def prefix(path,n):
    with path.open("rb") as f:
        lines=[next(f) for i in range(n)]
    return [json.loads(line) for line in lines],blob(b"".join(lines))


def live(root,name):
    folder=root/"run"/name
    spec=read(root/"design.json")["waves"][name]
    meta=read(folder/"run.json")
    assert spec["arm"]==meta["method"] and spec["seeds"]==meta["seeds"] and meta["worlds"]==4096
    end=read(folder/"live.json")
    n=end["update"]
    rows,proof=prefix(folder/"blocks.jsonl",n)
    assert rows[-1]==end and n>=2
    with (folder/"masks.bin").open("rb") as f:
        packed=f.read(32*n*8*64)
    masks=np.frombuffer(packed,dtype=np.uint8).reshape(n,32,8,64)
    assert np.all(np.unpackbits(masks,axis=3).sum(3)==128)
    for i,row in enumerate(rows,1):
        assert row["mask"]==blob(masks[i-1].tobytes()) and row["physical_steps"]==i*1638400
        assert row["update"]==i and row["quota"]==128
    lanes={}
    for s in map(str,spec["seeds"]):
        progress,h=prefix(folder/s/"progress.jsonl",n)
        assert all((r["update"],r["policy_decisions"],r["optimizer_steps"],r["physics_steps"])==
                   (i,i*16384,i*32,i*1638400) and r["counts"]==rows[i-1]["counts"][s] for i,r in enumerate(progress,1))
        lanes[s]=dict(progress_prefix=h,warnings=sum(v["counts"]["warn_any"] for v in progress),
                      falls=sum(v["counts"]["falls"] for v in progress))
    data=dict(wave=name,update=n,learners=lanes,training_actions=n*8*16384,physical_steps=n*8*1638400,
              pairs_512_checked=n*32*8,mask_prefix=blob(packed),blocks_prefix=proof,elapsed=end["from_process_s"])
    if "balance" in end:
        values=np.asarray([r["balance"] for r in rows])
        assert np.isfinite(values).all() and np.all(values[:,:,1:4].sum(2)==128)
        data["mean_seats"]=values[:,:,1:4].mean((0,1)).tolist()
        data["mean_ordinary_coverage32"]=float(values[:,:,15].mean())
    return data


if __name__=="__main__":
    root=Path(sys.argv[1])
    old=root/"behave18"
    new=root/"balance20"
    assert __debug__ and os.getenv("CODEX_HOOK")=="0"
    waves=[live(old,"c03-N_guard"),live(new,"b01-N_q50")]
    plans=[read(old/"plan"/f"c{i:02d}.json") for i in range(3,9)]
    assert all(len(v["arms"])==9 for v in plans)
    assert not {s for v in plans for s in v["seeds"]}&{s for v in read(new/"design.json")["waves"].values() for s in v["seeds"]}
    owners={}
    for f in Path("/proc").glob("[0-9]*/cmdline"):
        try:cmd=f.read_bytes().split(b"\0")
        except (OSError,PermissionError):continue
        if not cmd or b"python" not in cmd[0]:continue
        for name in ("rf_behavior_train.py","rf_balance_train.py","rf_balance_campaign.py","rf_balance_probe.py","rf_balance_ship.py"):
            if any(v.endswith(("/"+name).encode()) for v in cmd):
                owners.setdefault(name,[]).append(int(f.parent.name))
    stamp=dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat(timespec="seconds")
    summary=dict(time=stamp,source=blob(Path(__file__).read_bytes()),waves=waves,old_more=sum(len(v["arms"]) for v in plans),
                 fresh=len(read(new/"design.json")["order"]),processes=owners,
                 sessions=sorted(s for s in subprocess.check_output(["tmux","ls","-F","#S"],text=True).splitlines() if s.startswith("rf")),
                 shipping={r.name:read(r/"shipping/status.json") for r in (old,new)})
    print(json.dumps(summary,sort_keys=True,indent=2))
