"""Recompute the Go2 price/switch checks on a CPU from Git evidence only."""
import hashlib
import json
from pathlib import Path
from statistics import median
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from robofidelity import cost21 as rules,private21 as private,cost_plan as plan


def read(path):return json.loads(path.read_bytes())
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def check(folder):
    assert __debug__
    d=read(folder/"plan.json")
    assert d["screen"]==plan.screen() and d["pilot"]==plan.pilot() and d["sequence"]==list(plan.screen())
    assert d["deadline"] is None and all(digest(ROOT/k)==v for k,v in d["pins"].items())
    assert all(digest(folder/(k+".json"))==h for k,h in d["evidence"].items())
    for k in d["evidence"]:
        if k.startswith("rounded-"):
            a=read(folder/(k+".json"))
            assert all(a["summary"][m]["admissible"] for m in ("fixed","mvjt","roundjt"))
            assert all(v["timed_hash_matches"]==len(a["rates"]) and v["exact_decisions"]==9
                       for v in a["summary"].values())
    rejected=read(folder/"line-4096.json")["summary"]
    assert all(not rejected[k]["admissible"] for k in ("lineforce","massforce","conejt"))
    grids=[read(folder/(key+".json")) for key in ("grid","extension")]
    for data in grids:
        assert data["binary"]==d["binary"] and data["source"]==digest(ROOT/"tools/rf_cost_grid.py")
        for k in data["widths"]:
            rows=[r for r in data["rows"] if r["k"]==k]
            assert [r["b"] for r in rows]==list(range(10))
            assert all(r["part"]==("fit" if r["b"]<6 else "test") for r in rows)
            assert rules.freeze(rows[:6])==data["table"][str(k)]
        assert all(not any(r["delta"].values()) and sum(r["quotas"])==r["k"] for r in data["identity"])
        holdout=[r for r in data["rows"] if r["part"]=="test" and r["k"] not in (0,4096)]
        assert rules.heldout(data["table"],holdout)==data["score"]
    meter=read(folder/"meter.json")
    assert meter["grids"]==[digest(folder/(k+".json")) for k in ("grid","extension")]
    table=private.verified(grids,meter)
    for k in meter["panels"][0]["ms"]:
        rows=meter["panels"]
        price=median(r["ms"][k]/r["ms"]["1024"] for r in rows)*median(r["ms"]["1024"] for r in rows)
        assert table[int(k)]["paired_ms"]==price
        assert sorted(r["order"].index(int(k)) for r in rows)==sorted(list(range(9))*2)
    for b in (0,1):
        assert sorted(r["k"] for r in meter["switches"] if r["block"]==b)==list(private.WIDTHS)
    total={k:sum(r["ms"][k] for r in meter["switches"]) for k in ("auto","dual")}
    assert total==meter["ms"] and meter["saving_pct"]==100*(1-total["auto"]/total["dual"])
    replay=read(folder/"replay.json")
    assert replay["meter"]==digest(folder/"meter.json") and replay["cost"]==private.relative_cost(table)
    assert set(replay["methods"])==set(private.POLICIES)
    for r in replay["methods"].values():
        assert sum(r["histogram"])==480 and sum(i*x for i,x in enumerate(r["histogram"]))==480 and r["private"]
    c=read(folder/"control.json")
    assert c["exact"] and c["signal_hashes"]==168 and c["raw"]["worlds"]==9216 and not c["differences"]
    assert c["reference"]==d["dependencies"]["joint20/scores/f1-fine-512.json"]
    assert c["raw"]["solver"]=="roundjt" and c["raw"]["training_updates"]==0
    print("verified",len(table),"widths",len(meter["switches"]),"actions; frozen signals",c["signal_hashes"])
    if (folder/"gates.json").exists():
        g=read(folder/"gates.json")
        assert digest(folder/"plan.json")==g["plan"] and set(g["evidence"])==set(d["gates"])
        assert all(digest(folder/(k+".json"))==h for k,h in g["evidence"].items())
        a=read(folder/"pilot-audit.json")
        assert set(a["times"])==set(d["pilot"]) and set(a["proofs"])==set(d["pilot"])-{"pilot-serial"}
        assert all(x["exact"] for x in a["proofs"].values())
        print("verified",len(a["times"]),"pilots, gate and calibration charge",round(g["calibration_s"],2))


if __name__=="__main__":check(ROOT/"data/cost21")
