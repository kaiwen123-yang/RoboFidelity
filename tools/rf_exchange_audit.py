"""Cross-order analysis for the CPU exchange experiment. Keep all four orders per seed."""
import hashlib
import json
import math
from pathlib import Path
import random
from statistics import mean
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from robofidelity import exchange22 as spec


def sha(b):return hashlib.sha256(b).hexdigest()


class Source:
    """Accept the four published packages or the exact source CPU directory."""
    def __init__(self,root):
        self.root=root
        self.folder=(root/"cpu").is_dir()
        self.live=None

    def start(self,o):
        if self.live:self.live.close()
        if not self.folder:
            file=self.root/f"order-{o}.zip"
            receipt=json.loads((self.root/"index.json").read_bytes())["assets"][file.name]
            assert file.stat().st_size==receipt["bytes"] and sha(file.read_bytes())==receipt["sha256"]
            self.live=zipfile.ZipFile(file)
            assert len(set(self.live.namelist()))==len(self.live.namelist())==132

    def read(self,name,h):
        p="cpu/"+name
        data=self.live.read(p) if self.live else (self.root/p).read_bytes()
        assert sha(data)==h
        return json.loads(data) if name.endswith(".json") else None


def extract(root):
    src=Source(root)
    design=(root/"design.json").read_bytes()
    assert sha(design)=="2217717b21996e1d763108dcd24b77a66221d665bbacaf27e7b64e96d61fa89b"
    cfg=json.loads(design)
    assert cfg["tasks"]==spec.cases() and cfg["model"]==sha((root/"model.json").read_bytes())
    summary=(root/"results/complete.json" if src.folder else root/"complete.json").read_bytes()
    proof=json.loads(summary)
    assert proof["plan"]==sha(design) and len(proof["receipts"])==48
    table=[]
    groups=[]
    for order in spec.ORDERS:
        src.start(order)
        for seed in spec.HOLD:
            name=spec.group(seed,order)
            row=src.read(name+".json",proof["receipts"][name])
            assert row["seed"]==seed and row["order"]==order
            groups.append(row)
            info={}
            arms={}
            for arm in spec.ARMS:
                label=name+"-"+arm
                data=src.read(label+".json",row["receipts"][arm])
                arms[arm]=data
                src.read(label+".pt",data["checkpoint"])
                assert data["spec"]==cfg["tasks"][label] and data["frozen"]==cfg["model"]
                assert data["state"]==row["state"] and data["parent"]==row["origin"]
                control=data["tests"]["32"]
                a=row["arms"][arm]
                assert a["passed"]==control["success"]==sum(map(all,control["flags"]))
                assert a["falls"]==control["fall"]==sum(r&1 for r in control["reason"])
                assert a["limits"]==control["limit"]==sum(bool(r&2) for r in control["reason"])
                assert a["early"]==data["tests"]["8"]["success"]
                assert a["steps"]==1024000 and len(data["moves"])==1024
                assert len(data["rows"])==32 and all(r["counts"]==[4]*32 for r in data["rows"])
                assert a["changed"]==sum(data["moves"])
                assert data["first"]==arms["random"]["first"]
                info[arm]=dict(success=a["passed"],falls=a["falls"],limit=a["limits"],early=a["early"],
                           changes=a["changed"],first_four=sum(data["moves"][:128]),
                           active=sum(bool(k) for k in data["moves"]),
                           choose_s=sum(z["selector_s"] for z in data["rows"]))
            assert arms["matched"]["moves"]==arms["exchange"]["moves"]
            assert arms["pulse"]["moves"][:128]==arms["exchange"]["moves"][:128]
            assert not any(arms["pulse"]["moves"][128:])
            def masks(arm):
                payload=bytes.fromhex("".join(r["mask"] for r in arms[arm]["rows"]))
                assert len(payload)==2048
                return [int.from_bytes(payload[i:i+2],"big") for i in range(0,2048,2)]
            a,b,c=map(masks,("random","exchange","matched"))
            assert all((x^y).bit_count()==(x^z).bit_count()==2*v and
                       (y^z).bit_count() in (0,2) and (x&y)==(x&z)
                       for x,y,z,v in zip(a,b,c,arms["exchange"]["moves"],strict=True))
            table.append(dict(seed=seed,order=order,branches=info,
                              different_from_sham=sum(v!=w for v,w in zip(b,c,strict=True))))
    if src.live:src.live.close()
    assert spec.summary(groups)==proof["summary"]
    return table,sha(summary),proof["summary"]


def bootstrap(vals,weights):
    # Exploratory paired percentile interval, resample whole parent identities.
    assert len(vals)==12
    y=sorted(sum(vals[i] for i in b)/12 for b in weights)
    return dict(mean=mean(vals),p025=y[math.floor(.025*len(y))],p975=y[math.ceil(.975*len(y))-1],
                positive=sum(x>0 for x in vals),negative=sum(x<0 for x in vals),ties=vals.count(0))


def evaluate(table,summary):
    assert len(table)==48 and {(r["seed"],r["order"]) for r in table}=={(s,o) for s in spec.HOLD for o in spec.ORDERS}
    rng=random.Random(184950)
    weights=[[rng.randrange(12) for _ in range(12)] for _ in range(10000)]
    body={}
    for k in spec.ARMS:
        rows=[r["branches"][k] for r in table]
        total={field:sum(r[field] for r in rows) for field in rows[0]}
        body[k]=dict(total=total,active_share=total["active"]/49152,seat_share=total["changes"]/196608,
                     selector_ms_per_action=total["choose_s"]*1000/49152,
                     success_pct=100*total["success"]/1440,fall_pct=100*total["falls"]/1728)
    contrasts={}
    for pair,base in summary["contrast"].items():
        m,b=pair.split("_")
        diff=[]
        for s in spec.HOLD:
            def effect(row,key):
                return row["branches"][m][key]-row["branches"][b][key]
            rows=[r for r in table if r["seed"]==s]
            delta=[[effect(r,"success"),effect(r,"falls")] for r in rows]
            avg,lower,fall,higher=spec.prior.label(delta)
            diff.append(dict(seed=s,success=avg,unfavorable_success=lower,fall=fall,
                             unfavorable_fall=higher,early=mean(effect(r,"early") for r in rows),
                             stable=all(x>0 and y<=0 for x,y in delta)))
        metrics={k:bootstrap([d[k] for d in diff],weights) for k in
                 ("success","unfavorable_success","fall","unfavorable_fall","early")}
        assert [metrics[k]["mean"] for k in ("success","unfavorable_success","fall","unfavorable_fall")]==base["means"]
        contrasts[pair]=dict(consistent=base["consistent"],by_order=base["orders"],
                             stable_seeds=sum(d["stable"] for d in diff),estimates=metrics)
    diff=sum(r["different_from_sham"] for r in table)
    return dict(arms=body,pairs=contrasts,different_from_sham=diff,effective_seat_share=diff/196608,
                gate=all(contrasts[k]["consistent"]
                  for k in ("exchange_random","exchange_matched")))


def run(root,dest):
    rows,h,summary=extract(root)
    result=dict(source=sha(Path(__file__).read_bytes()),complete=h,measurements=rows,**evaluate(rows,summary),
                scope="Exploratory 352 continuation of previously seen identities. Percentile intervals over "
                      "12 whole seeds keep the four PPO orders paired. No independent E12 or GPU claim.")
    with dest.open("x",encoding="utf8") as f:json.dump(result,f,sort_keys=True,allow_nan=False)


if __name__=="__main__":
    if not __debug__:raise ValueError("assertions required")
    run(Path(sys.argv[1]),Path(sys.argv[2]))
