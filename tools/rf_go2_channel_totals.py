"""Summarize complete, independently released Go2 action interventions."""
import argparse
import json
from pathlib import Path
import hashlib

RULES=("det","sample_front","sample_rest")


def verified(path,expected):
    content=path.read_bytes()
    if hashlib.sha256(content).hexdigest()!=expected:raise ValueError("release mismatch")
    return json.loads(content)


def summarize(first,second):
    sha1="1059883b944683299b50ea597bddd0ffd835ddb7bc6d14240ae4abb6fc8d306a"
    sha2="cc7344d40ddd82bc7ff322765731cbd8e37c8bc245e0d38e2be59d84934dfd0b"
    a=verified(first,sha1)
    b=verified(second,sha2)
    if len(a["rows"])!=624 or len(b["records"])!=364:raise ValueError("coverage")
    out=dict(sources={first.name:sha1,second.name:sha2},screen={},replication={})
    screen={}
    for row in a["rows"]:
        key=row["name"],row["policy_seed"]
        screen.setdefault(key,{})[row["rule"]]=row
    if len(screen)!=208 or not all(set(q)==set(RULES) for q in screen.values()):raise ValueError("identity")
    for block in ("c01","c02","both"):
        rows=[v for (w,s),v in screen.items() if block=="both" or w.startswith(block)]
        diff=[r["det"]["fell"]-r["sample_front"]["fell"] for r in rows]
        out["screen"][block]=dict(n=len(rows),per_rule=len(rows)*32,
            totals={k:{m:sum(r[k][m] for r in rows) for m in ["fell","joint","warnings","before_stop","before_restart"]} for k in RULES},
            front_reduced=sum(v>0 for v in diff),front_increased=sum(v<0 for v in diff))
    for kind,index in (("prior_fall",1),("matched",2)):
        ids={(pair[0],pair[index]) for pair in b["design"]["pairs"]}
        group=[r for r in b["summary"] if (r["wave"],r["seed"]) in ids]
        if len(ids)!=14 or len(group)!=14:raise ValueError("control")
        gaps=[sum(r["feedback"])-sum(r["motor"]) for r in group]
        out["replication"][kind]=dict(n=len(group),per_stream=len(group)*32,
            det=sum(r["det"] for r in group),
            by_stream={k:[sum(r[k][j] for r in group) for j in range(3)] for k in b["design"]["modes"]},
            motor_better=sum(d>0 for d in gaps),motor_worse=sum(d<0 for d in gaps),ties=gaps.count(0))
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("channels",type=Path);p.add_argument("replication",type=Path)
    args=p.parse_args()
    print(json.dumps(summarize(args.channels,args.replication),indent=2,sort_keys=True))
