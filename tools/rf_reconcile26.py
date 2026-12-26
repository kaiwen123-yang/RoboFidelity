"""Recompute long23 delivery from receipts, archives and per-case results. CPU only."""
import argparse
import collections
import hashlib
import json
import math
from pathlib import Path
import statistics as stats
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.rf_pool import check, read, sha, write
from tools.rf_report23 import GPU, CPU, STEPS, ARMS, compare

SCALE = "25af74c5fac0583472a1db3adcc95f7b327fc4efa520c305fac4cc78242158f2"


def signature(row):
    return hashlib.sha256(json.dumps(row, sort_keys=True, allow_nan=False).encode()).hexdigest()


def score(r):
    panels = r["panels"]
    check(set(panels) == {"straight", "lag30", "now"} and
          all(0 <= x <= 320 for x in panels.values()) and sum(panels.values()) == r["strict"], "panels")
    ok = (min(panels.values()) >= 256 and r["strict"] >= 816 and
          r["fall"] <= 11 and r["joint_limit"] == r["nonfinite"] == 0)
    check(r["qualified"] == ok, "verdict")
    return ok


def timeline(rows, elapsed):
    prev = set()
    confirm, once, hist = {}, {}, []
    for u in STEPS:
        hit = {s for s, r in rows[u].items() if score(r)}
        for s in hit:
            once.setdefault(s, (u, elapsed[u, s]))
        for s in hit & prev:
            confirm.setdefault(s, (u, elapsed[u, s]))
        hist.append([u, len(hit), len(hit & prev), len(confirm)])
        prev = hit
    return dict(first=once, confirmations=confirm, history=hist,
                retained=len(prev & confirm.keys()), end=len(prev))


def audit(root, key):
    src = root / "receipts"
    path = src / (key + ".json")
    tr = read(path)
    check(tr["plan"] == GPU and tr["verified"] and tr["id"] == key, "training")
    train = read(root / "audit" / (key + ".json"))
    check(train["receipt"] == sha(path), "training audit")
    ids = tr["job"]["seeds"]
    check(len(set(ids)) == len(ids) == 24 and set(map(int, train["models"])) == set(ids), "seed set")
    for s, m in train["models"].items():
        check(len(m["trace"]) == 512 and set(map(int, m["snapshots"])) == set(STEPS), "state coverage")
    rows, clocks, traces = {}, {}, {}
    loop = total = 0.
    latest = tr["ended"]
    for u in STEPS:
        rows[u] = {}
        for part in range(3):
            k = f"{key}-e{u}-{part}"
            rec = read(src / (k + ".json"))
            file = root / "eval" / (k + ".json")
            raw = file.with_name(k + "-rows.json")
            check(rec["id"] == k and rec["plan"] == GPU and rec["verified"] and
                  rec["job"]["parent"] == key and rec["job"]["step"] == u and
                  latest <= rec["started"] <= rec["ended"], "clock or parent")
            latest = rec["ended"]
            check(sha(file) == rec["score"] and sha(raw) == rec["raw"], "E12 artifact")
            ev = read(file)
            check(ev["raw"] == rec["raw"] and ev["rows"] == rec["rows"] and
                  ev["physics_ms"] == .2 and ev["mjwarp"] == "4.0.0", "E12 protocol")
            total += rec["seconds"]
            loop += ev["loop_s"]
            rr = read(raw)["rows"]
            check(len(rr) == 24 and [x["seed"] for x in rec["rows"]] == ids[part*8:part*8+8], "panel width")
            for r in rec["rows"]:
                s = r["seed"]
                check(s not in rows[u] and r["update"] == u and
                      r["checkpoint"] == tr["models"][str(s)]["ck"][str(u)], "identity")
                rs = [z for z in rr if z["seed"] == s]
                check(len(rs) == 3 and {x["panel"]: x["strict"] for x in rs} == r["panels"], "raw panels")
                check(all(x["actor"] == r["actor"] and x["checkpoint"] == r["checkpoint"]
                          and x["update"] == u for x in rs), "actor")
                check(all(sum(x["all384"][q] for x in rs) == r[q]
                          for q in ("fall", "joint_limit", "warnings", "nonfinite")), "incidents")
                traces[u, s] = signature({x["panel"]: {k:v for k,v in x.items()
                                                       if k not in ("checkpoint", "method")} for x in rs})
                rows[u][s] = r
                clocks[u, s] = rec["ended"] - tr["started"]
    z = timeline(rows, clocks)
    full = max(clocks.values())
    qual = len(z["confirmations"])
    final = rows[512]
    out = dict(**z, train_s=tr["seconds"], judge_s=total, judge_loop_s=loop, full_s=full,
               gap_s=full-tr["seconds"]-total, qualified=qual, rate=qual*3600/full,
               to_k_s=max((t for _, t in z["confirmations"].values()), default=None),
               warnings=sum(a["warnings"] for a in train["models"].values()),
               final={k:sum(r[k] for r in final.values()) for k in ("strict", "fall", "joint_limit", "nonfinite")},
               final_per_seed={s:[r["strict"],r["fall"],*map(r["panels"].get, ("now","lag30","straight"))]
                               for s,r in final.items()})
    if key[3:].startswith(("tile", "native")):
        file = root / "train" / key / "p0" / "complete.json"
        out["training_components_s"] = read(file)["spent"]
    return out, train["models"], traces


def compare_layouts(ref, cand):
    a, x, r = ref
    b, y, t = cand
    ident = compare(x,y)
    diff = [k for k in r if r[k] != t[k]]
    check(r.keys() == t.keys(), "E12 coverage")
    valid = ident["exact"] and not diff and a["qualified"] == b["qualified"] > 0
    return dict(matches=ident["matches"], first_updates=dict(collections.Counter(
        str(p["first_update"]) for p in ident["differences"])), raw_agreement=len(r)-len(diff),
        first_raw=diff[:1], train_ratio=a["train_s"]/b["train_s"],
        time_ratio=a["to_k_s"]/b["to_k_s"] if valid else None, verified=valid)


def micro(d):
    check(d["coverage"] and d["plan"] == SCALE and len(d["records"]) == 36, "scale23 coverage")
    raw = {}
    for k, rec in d["records"].items():
        j = rec["job"]
        check(k == f"w{j['block']}-{j['worlds']}-{j['warps']}" and
              rec["plan"] == SCALE and len(rec["rows"]) == 5, "warp task")
        clean = {}
        for mode,r in rec["rows"].items():
            a,b = [stats.median(r["ms"][key]) for key in ("scalar","warp")]
            check(r["eligible"] and r["bad"] == r["near_plane"] == 0 and
                  r["reference"] == r["actual"] and r["first"] is None and r["repeat"] is None and
                  r["newton"][0] == r["newton"][1] and math.isclose(a/b,r["gain"]), "warp verification")
            clean[mode] = [a,b,a/b]
        raw[k] = clean
    return raw


def reconcile(root):
    d = root / "long23"
    for sub, name, version, n in (("long23","plan",GPU,550), ("long23cpu","cpu",CPU,48),
                                  ("scale23","plan",SCALE,36)):
        path = root / sub
        end = read(path / "lanes-complete.json")
        check(sha(path / (name+".json")) == end["plan"] == version and len(end["states"]) == n
              and set(end["states"].values()) == {"done"}, "termination")
    report = read(d / "report.json")
    data, checks = {}, {}
    for block in (1,2):
        prefix = f"b{block}-"
        cache = {a:audit(d,prefix+a) for a in ARMS}
        for a,(row,_,__) in cache.items():
            ref = report["blocks"][str(block)]["arms"][a]
            check(ref["actual_s"] == row["full_s"] and
                  ref["confirmed"] == {str(s):u for s,(u,t) in row["confirmations"].items()} and
                  ref["terminal_retained"] == row["retained"] and
                  ref["delivery_s"] == sorted(t for _,t in row["confirmations"].values()), "report mismatch")
            data[prefix+a] = row
        for name,p in report["blocks"][str(block)]["pairs"].items():
            r = compare_layouts(cache[p["ref"]], cache[name])
            check(r["matches"] == p["identity"]["matches"], "trace mismatch")
            checks[prefix+name] = r
    totals = {}
    for a in ARMS:
        arms = [data[f"b{b}-{a}"] for b in (1,2)]
        agg = {k:sum(r[k] for r in arms) for k in ("train_s", "judge_s", "judge_loop_s", "full_s",
                "qualified", "retained", "end", "warnings")}
        agg["to_k_s"] = sum(r["to_k_s"] for r in arms) if all(r["to_k_s"] for r in arms) else None
        agg["rate"] = 3600*agg["qualified"]/agg["full_s"]
        agg["strict_pct"] = 100*sum(r["final"]["strict"] for r in arms)/(48*960)
        agg["fall_pct"] = 100*sum(r["final"]["fall"] for r in arms)/(48*1152)
        totals[a] = agg
    return dict(plans=dict(go2=GPU, cpu=CPU, scale=SCALE), report_sha256=sha(d/"report.json"),
        scale_sha256=sha(d/"upload/scale-results.json"), arms=data, totals=totals, layouts=checks,
        scalar_ms_warp_ms_ratio=micro(read(d/"upload/scale-results.json")),
        scope="Two development blocks, full 512 then retrospective E12. No B3, no 512-update B0. Raw E12 includes trajectory digests.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("output",type=Path)
    a = p.parse_args()
    obj = reconcile(a.root)
    if a.output.exists():
        check(read(a.output) == json.loads(json.dumps(obj)), "existing output differs")
    else:
        write(a.output,obj)
    print(sha(a.output))
