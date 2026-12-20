"""Compact the two completed Go2 screening blocks without duplicating their archives."""
import argparse
import json
import hashlib
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools"),str(ROOT/"scripts")]
from tools.rf_behavior_campaign import screen
from tools.rf_world_state import load,digest,check
from tools.rf_behavior_snapshot import report,collect
from tools.rf_balance_campaign import verify_coverage


def compact(base):
    rows=collect(base,1)+collect(base,2)
    summary=report(rows)
    waves={p.stem:load(p) for p in sorted((base/"analysis").glob("c0[12]-*.json"))}
    check(len(rows)==208 and len(waves)==26 and screen(waves)==load(base/"screen.json"),"selection")
    gates={w:verify_coverage(base,None,w)[512] for w in waves}
    subset=[]
    for r in rows:
        w="c%02d-%s"%(r["block"],r["arm"])
        v=gates[w][r["seed"]]
        check(v["strict"]==r["final"]["passed"] and v["other_gates_pass"]-v["strict"]==r["final"]["exchange"],"raw gates")
        subset.append({k:r[k] for k in ("arm","seed","block","final","confirmed","previous")}|
                      {k:v[k] for k in ("complete","no_exchange_complete")})
    return dict(summary=summary,rows=subset,selection=screen(waves),
                source=digest(__file__),screen=digest(base/"screen.json"),
                binding={w:digest(base/"analysis"/(w+".json")) for w in waves})


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("base",type=Path)
    p.add_argument("dest",type=Path)
    arg=p.parse_args()
    doc=compact(arg.base)
    arg.dest.write_text(json.dumps(doc,sort_keys=True,allow_nan=False)+"\n")
    print(doc["selection"],doc["summary"]["mae384_pp"])
