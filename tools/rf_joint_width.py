"""Audit execution sizes and paired timing, using flat JSON inputs or released trial .zip files."""
from collections import Counter
from pathlib import Path
import hashlib
import json
import math
import statistics
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def shape(r, group):
    n = r["width"]
    sizes = Counter()
    splits = 0
    steps = 0
    for block in r["choices"]:
        if len(block)!=32:
            raise ValueError("rollout")
        for _,high in block:
            if len(high)!=n or set(high)-{0,1}:
                raise ValueError("lane")
            splits += int(len(set(high))>1)
            for i in range(0,n,group):
                for level,count in Counter(high[i:i+group]).items():
                    sizes[count*512,level] += 1
                    steps += count*512*50*(1+level)
    if steps!=r["substeps"] or len(r["choices"])!=r["updates"]:
        raise ValueError("work drift")
    return dict(calls=sum(sizes.values()),mixed=splits,work=steps,by_size={
        str(k):[sizes[k,0],sizes[k,1]] for k in sorted({x[0] for x in sizes})})


def timings(r):
    base = r["reference"]
    out = {}
    for k,v in r["summary"].items():
        ratios = [b[k]["ms"]/b[base]["ms"] for b in r["rates"]]
        if (len(ratios)%2 or len(ratios)!=r["blocks"] or
            abs(100*(1-statistics.median(ratios))-v["median_saving_pct"])>1e-9 or
            any(b[k]["final"]!=b[base]["final"] or b[k]["warning"]!=b[base]["warning"] for b in r["rates"]) or
            not v["admissible"] or not v["event_match"] or v["exact_decisions"]!=9):
            raise ValueError("invalid timing, partial test or drift")
        reverse = [math.sqrt(x*y) for x,y in zip(ratios[::2],ratios[1::2])]
        pooled = sum(b[k]["ms"] for b in r["rates"])/sum(b[base]["ms"] for b in r["rates"])
        out[k] = dict(median_pct=v["median_saving_pct"],wins=v["wins"],blocks=len(ratios),
                      reverse_pct=100*(1-statistics.median(reverse)),reverse_wins=sum(x<1 for x in reverse),
                      pooled_pct=100*(1-pooled),ratio_iqr=v["ratio_iqr"])
    return out


def report(source):
    hashes = {}
    def read(name):
        plain = source/(name+".json")
        if plain.is_file():
            buf = plain.read_bytes()
        else:
            with zipfile.ZipFile(source/(name+".zip")) as z:
                buf = z.read("results/"+plain.name)
        hashes[name] = hashlib.sha256(buf).hexdigest()
        return json.loads(buf)

    grid = {str(n):timings(read(f"grid-{n}")) for n in (512,1024,2048,4096)}
    selected = read("selection")
    if selected["indexed"]!=max((k for k in grid["4096"] if k.startswith("quad")),
                                key=lambda k:grid["4096"][k]["median_pct"]):
        raise ValueError("selection")
    trials = {}
    for k in ("r1-protected","r2-protected","r3-protected","r4-protected","sm-gray","sm-joint","sm-groups"):
        r = read(k)
        trials[k] = shape(r,4 if k=="sm-groups" else 8)
        if k.startswith("sm-"):
            proof = json.loads((ROOT/"data/joint20"/(k+".json")).read_bytes())
            if proof["trial"]!=hashes[k] or proof["grouped_calls"]!=trials[k]["calls"]:
                raise ValueError("policy binding")
    totals = Counter()
    for k,v in trials.items():
        if k.startswith("r"):
            totals.update({size:sum(counts) for size,counts in v["by_size"].items()})
    return dict(schema="rf.joint.width.1",grid=grid,selection=selected["indexed"],profile=trials,
                prior_calls=dict(totals),sha256=hashes,
                scope="Shape counts are exact on archived choices. Do not impute unmeasured widths or combine rates as training time.")


if __name__=="__main__":
    data = report(Path(sys.argv[1]))
    dest = ROOT/"data/joint20/width.json"
    if dest.exists():
        if json.loads(dest.read_bytes())!=data:
            raise ValueError("report changed")
    else:
        dest.write_bytes((json.dumps(data,sort_keys=True,indent=2)+"\n").encode())
    print(data["selection"],data["prior_calls"])
