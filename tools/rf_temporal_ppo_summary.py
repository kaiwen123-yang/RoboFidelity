"""Check first-update Go2 temporal interventions. Standard library for compact records."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT/"data/rf_temporal_ppo"
ORDER=["base","periodic","clustered","low"]
FINE={"base":list(range(32)),"periodic":list(range(0,32,4)),
      "clustered":[4,5,6,7,20,21,22,23],"low":[]}


def sha(file):
    return sha256(file.read_bytes()).hexdigest()


def load(file):
    return json.loads(file.read_bytes())


def check(value,reason):
    if not value:
        raise ValueError(reason)


def verify(folder=DEST, raw=None):
    anchor=load(ROOT/"data/rf_train/first8.json")
    rows=[]
    for i,seed in enumerate(range(8231,8239)):
        a=load(folder/f"seed-{seed}.json")
        controls=[r for r in anchor["trials"] if r["solver"]=="fixed" and r["seed"]==seed]
        check(len(controls)==2 and seed==a["seed"],"bad comparison")
        trial=a["conditions"]
        check(list(trial)==ORDER[i%4:]+ORDER[:i%4],"order")
        for name,v in trial.items():
            check(v["mode"]==name and v["seed"]==seed and v["initial"]==controls[0]["initial"],"identity")
            check(v["protocol"]["fine"]==FINE[name],"wrong schedule")
            check(v["physics"]==512*50*(32+len(FINE[name])) and v["adam"]==32 and v["actions"]==16384,"budget")
            check(v["source"]["source"]==sha(ROOT/"tools/rf_temporal_ppo.py") and
                  v["source"]["clock"]==sha(ROOT/"tools/rf_temporal_control.py"),"code mismatch")
            check(v["clocks"][0][:2]==[32,512] and v["clocks"][0][2]<.00005,"time")
            if raw:
                p=raw/f"{seed}-{name}"
                check(v==load(p/"result.json"),"wrong result")
                for key,file in (("npz","first_update.npz"),("log","progress.jsonl"),("checkpoint","update-000001.pt")):
                    check(v[key]==sha(p/file),"modified "+key)
            if name=="base":
                check(v["matches_prior"] and v["probe_matches_prior"] and
                      all(r["actor_final"]==v["actor"] and r["probe_sha256"]==v["npz"] for r in controls),
                      "base failed to reproduce")
                continue
            pair=a["vs_base"][name]
            arrays=pair["arrays"]
            check(arrays["ids"]["bytes_equal"] and arrays["initial"]["bytes_equal"],"RNG mismatch")
            exchange=pair["events"]["swap"]
            positive=pair["events"]["positive_advantage"]
            check(exchange["left"]==trial["base"]["counts"]["exchange_events"] and
                  exchange["right"]==v["counts"]["exchange_events"] and
                  exchange["lost"]+exchange["gained"]==arrays["swap"]["changed"],"event mismatch")
            rows.append(dict(seed=seed,mode=name,swap=arrays["swap"]["changed"],
                             advantage_flips=positive["lost"]+positive["gained"],
                             actor_delta_pct=100*pair["actor_update"]["relative"],
                             actor_delta_cos=pair["actor_update"]["cosine"],warnings=v["counts"]["warn_any"]))
    grouped={}
    coarse={x["seed"]:x["actor_delta_pct"] for x in rows if x["mode"]=="low"}
    for method in ORDER[1:]:
        entries=[r for r in rows if r["mode"]==method]
        values=[r["actor_delta_pct"] for r in entries]
        grouped[method]=dict(median_pct=median(values),min_pct=min(values),max_pct=max(values),
           wins_over_low=sum(r["actor_delta_pct"]<coarse[r["seed"]] for r in entries),
           exchange_changes=sum(r["swap"] for r in entries),sign_changes=sum(r["advantage_flips"] for r in entries),
           warning_windows=sum(r["warnings"] for r in entries))
    return dict(scope="Eight matched first PPO updates. Base matches archived seeds. No convergence claim.",
                rows=rows,groups=grouped)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write",action="store_true")
    p.add_argument("--raw",type=Path)
    p.add_argument("--folder",type=Path,default=DEST)
    args=p.parse_args()
    r=verify(args.folder,args.raw)
    dest=args.folder/"summary.json"
    if args.write:
        with dest.open("x",encoding="utf8") as f:
            json.dump(r,f,indent=2,allow_nan=False)
            f.write("\n")
    elif dest.exists():
        check(r==load(dest),"stale summary")
    print(json.dumps(r["groups"],indent=2))
