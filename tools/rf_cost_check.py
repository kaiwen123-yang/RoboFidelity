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
    previous=read(ROOT/"data/fuse20/frozen-e12.json")
    assert c["reference"]==previous["reference"] and c["source"]==d["pins"]["tools/rf_cost_control.py"]
    assert c["line"]==d["pins"]["robofidelity/rounded21.py"]
    for row,ref in zip(c["raw"]["rows"],previous["rows"],strict=True):
        raw=json.dumps(row,sort_keys=True,separators=(",",":")).encode()
        assert hashlib.sha256(raw).hexdigest()==ref["row_sha256"]
        assert sorted(row["hashes"])==previous["signals"]
    dry=read(folder/"dry.json")
    assert dry["source"]==digest(ROOT/"tools/rf_cost_dry.py") and dry["registration"]==digest(folder/"plan.json")
    assert dry["queue"]==d["pins"]["tools/rf_cost_queue.py"] and set(dry["rows"])==set(d["screen"])
    for name,row in dry["rows"].items():
        base=plan.twin(name[3:])
        if base:assert row==dry["rows"][name[:3]+base]
        assert row["steps"]=={"coarse":819200,"high":1638400}.get(d["screen"][name]["arm"],1024000)
    assert dry["calibration_test"]["warm"]["matched_saving_pct"]==0
    assert dry["calibration_test"]["cold"]["matched_saving_pct"]<0
    if (folder/"pair.json").exists():
        extra=read(folder/"pair.json")
        assert extra["source"]==digest(ROOT/"tools/rf_cost_pair.py") and extra["meter"]==digest(folder/"meter.json")
        for k in (1024,1280,2560,3072):
            samples=[r for r in extra["rows"] if r["k"]==k]
            assert len(samples)==8 and sum(r["order"][0]=="dual" for r in samples)==4
            m=extra["stats"][str(k)]
            pairs=[(sum(r["ms"]["auto"]),sum(r["ms"]["dual"])) for r in samples]
            assert m["automatic"]==table[k]["route"] and sum(a<b for a,b in pairs)==m["wins"]
            assert m["pooled_pct"]==100*(1-sum(a for a,_ in pairs)/sum(b for _,b in pairs))
            assert m["median_pct"]==100*(1-median(a/b for a,b in pairs))
    print("verified",len(table),"widths",len(meter["switches"]),"actions; frozen signals",c["signal_hashes"])
    if (folder/"gates.json").exists():
        g=read(folder/"gates.json")
        assert digest(folder/"plan.json")==g["plan"] and set(g["evidence"])==set(d["gates"])
        assert all(digest(folder/(k+".json"))==h for k,h in g["evidence"].items())
        a=read(folder/"pilot-audit.json")
        assert set(a["times"])==set(d["pilot"]) and set(a["proofs"])==set(d["pilot"])-{"pilot-serial"}
        assert all(x["exact"] for x in a["proofs"].values())
        pilots=read(folder/"pilots.json")
        assert pilots["source"]==digest(ROOT/"tools/rf_cost_snapshot.py")
        assert pilots["audit"]==digest(folder/"pilot-audit.json") and set(pilots["rows"])==set(d["pilot"])
        full=pilots["rows"]["pilot-serial"]
        for key,row in pilots["rows"].items():
            assert row["steps"]==16384000 and a["times"][key]==row["process_s"]
            assert sum(row["histogram"].values())==512 and sum(row["routes"].values())==64
            assert sum(int(k)*v for k,v in row["histogram"].items())==65536
            if key!="pilot-peers":
                assert row["mask"]==full["mask"] and row["warnings"]==full["warnings"]
        assert {s.split("/")[-1] for s in pilots["rows"]["pilot-shape"]["graph_widths"]}=={"mvjt","roundjt"}
        print("verified",len(a["times"]),"pilots, gate and calibration charge",round(g["calibration_s"],2))


if __name__=="__main__":check(ROOT/"data/cost21")
