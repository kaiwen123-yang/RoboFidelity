"""V3 long-run evidence. Offline by default. --collect reads completed text files
only via an explicitly supplied historical SSH alias and public GitHub metadata.
No remote Python, staging, scheduling or launcher calls.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
from pathlib import Path
import statistics as st
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "studies" / "v3"))
import audit_records as audit

OUT = ROOT / "data" / "v3_long"
ARMS = ("coupled", "peak", "swap", "band")
STAGES = ("reference", "long-F", "long-A")
CP = [1, *range(64, 513, 64)]
FIELDS = ("actor", "critic", "aux", "logstd", "optimizer", "rng", "cuda_rng",
          "episode_serial", "previous_gyro")
HIDE = set("id at elapsed_s last_update_s decisions_s checkpoint torch_peak_mib reserved source".split())
METRICS = ("mean_reward", "speed_mae", "grad_norm", "actor_loss", "critic_loss",
           "auxiliary_loss", "actor_delta", "bonus", "contrast", "curvature_rad2")
BUDGET = dict(updates=512, actions=8388608, steps=16384, physics=838860800)
POOL = "/root/autodl-tmp/MCP-RL-w61-joint/work/w61/pool/jobs"
PUB = "/root/autodl-tmp/P04-release-20261212-d57"
PROTOCOL = ROOT / "experiments/terrain_memory/p08/v3_campaign.json"
PLAN = json.loads(PROTOCOL.read_bytes())
assert __debug__ and PLAN["long"]["arms"] == list(ARMS)
assert PLAN["long"]["anchor"] == 8013


def read(path):
    return json.loads(path.read_bytes())


def encoded(x):
    return (json.dumps(x, sort_keys=True, indent=2, allow_nan=False, ensure_ascii=False)+"\n").encode()


def histogram(values):
    return [min(values), st.median(values), max(values)]


def stage_info(stage):
    assert stage in STAGES
    return {"reference": (4, 1), "long-F": (3, 8), "long-A": (1, 4)}[stage]


def collect(stage):
    """Materialize result.json byte-for-byte plus a compact readback report."""
    workers, lanes = stage_info(stage)
    job = "P04-dev-P8-v3-" + stage
    folder = "../" + job
    wave = folder + "/wave-00"
    raw = audit.raw(f"""show accepted/{stage}.json "$pool"/{job}.json {folder}.issued {folder}/result.json
show "$pub"/complete/{job}.json "$pub"/proofs/{job}-*.tar.json
show {wave}/go.json {wave}/wave.json {wave}/resources.jsonl
show {wave}/worker-*/rank.json {wave}/worker-*/lane-*/start.json
show {wave}/worker-*/lane-*/progress.jsonl {wave}/worker-*/lane-*/v3.json""")
    receipt = json.loads(raw["accepted/"+stage+".json"])
    ticket = raw[POOL+"/"+job+".json"]
    lease = json.loads(ticket)
    result = raw[folder+"/result.json"]
    r = json.loads(result)
    assert r["source"] == receipt["source"] == raw[folder+".issued"].decode().strip() == audit.source
    assert receipt["id"] == r["id"] == lease["job"] == job
    assert lease["state"] == "ended" and lease["exit_code"] == 0
    assert receipt["status"] == r["status"] == "trained"
    assert receipt["lease"] == audit.sha(ticket) and receipt["result"] == audit.sha(result)
    proof = json.loads(raw[PUB+"/complete/"+job+".json"])
    assert proof["job"] == job and proof["source"] == audit.source and proof["ticket_sha256"] == receipt["lease"]
    remote = audit.releases()
    assets = []
    for x in proof["assets"]:
        name = x["name"]
        assert json.loads(raw[PUB+"/proofs/"+name+".json"]) == x
        u = remote[name]
        assert u["id"] == x["id"] and u["state"] == "uploaded" and u["size"] == x["size"]
        assert u["digest"] == "sha256:"+x["sha256"] and u["browser_download_url"] == x["url"]
        assets.append({k:x[k] for k in ("name","id","size","sha256","url","at")})
    assert assets

    def file(s):
        b = raw[folder+"/"+s]
        assert audit.sha(b) == r["files"][s], s
        return b

    def get(s):
        return json.loads(file(s))

    w = get("wave-00/wave.json")
    go = get("wave-00/go.json")
    ranks = [get(f"wave-00/worker-{i}/rank.json") for i in range(workers)]
    assert w["records"] == r["records"] and w["workers"] == go["pids"] == sorted(a["pid"] for a in ranks)
    assert all(a["source"] == audit.source and a["rank"] == i and a["stage"] == stage and
               a["owner"] == lease["pid"] and a["clock"]["release"] == go["time"] for i,a in enumerate(ranks))
    clocks = [x["clock"] for x in ranks]
    start = go["time"]
    common = min(c["last"] for c in clocks)
    finish = max(c["last"] for c in clocks)
    assert finish-start == w["steady_s"] and common-start == w["common_s"]
    series = [json.loads(s) for s in file("wave-00/resources.jsonl").splitlines()]
    samples = [z for z in series if start <= z["mono"] <= common]
    assert samples and w["steady_gpu_samples"] == len(samples)
    assert all(z["gpu_pids"] == go["pids"] for z in samples)
    assert max(z["used_mib"] for z in series) == w["peak_gpu_mib"]
    summary = dict(stage=stage, receipt=receipt, assets=assets, registered=lease["registered"],
                   ended=lease["ended"], exit_code=lease["exit_code"], device=ranks[0]["device"],
                   torch=ranks[0]["torch"], common_samples=len(samples), common_s=w["common_s"],
                   mean_power_W=st.mean(z["power_w"] for z in samples),
                   clock_MHz=histogram([z["sm_mhz"] for z in samples]),
                   temperature_C=histogram([z["deg_c"] for z in samples]),
                   rank_last_minus_release_s=[v["last"]-v["release"] for v in clocks],
                   starts={}, progress={}, per_rank_graph={})
    assert len({(x["device"],x["torch"]) for x in ranks})==1
    for idx, rec in enumerate(r["records"]):
        path = rec["path"]
        rank,lane = divmod(idx,lanes)
        assert path == f"wave-00/worker-{rank}/lane-{lane}-{rec['arm']}-{rec['seed']}"
        assert dict(ranks[rank]["records"][lane],path=path) == rec
        ident = rec["arm"]+"-"+str(rec["seed"])
        initial=get(path+"/start.json")
        assert initial["initial_sha256"] == rec["state"]["initial"]
        assert initial["schedule_sha256"] == rec["state"]["schedule"]
        assert initial["seed"]==rec["seed"] and initial["optimizer_start"]==0
        expected_arm = "coupled" if rec["arm"] in ("peak", "swap") else rec["arm"]
        assert initial["arm"]==expected_arm
        if "actual_arm" in initial:
            assert initial["actual_arm"]==rec["arm"]
        summary["starts"][ident] = initial["initial_state_sha256"]
        if lanes>1:
            graph=get(path+"/v3.json")
            assert graph["capture_count"] == lanes and graph["optimizer_steps"]==lanes*16384
            assert graph["replays"]==lanes*(16384-4)
            summary["per_rank_graph"][str(rank)] = {k:graph[k] for k in ("capture_count","replays","optimizer_steps")}
        hist = [json.loads(s) for s in file(path+"/progress.jsonl").splitlines()]
        assert len(hist)==512 and audit.loghash(hist)==rec["state"]["log"]
        assert hist[-1]["totals"]==rec["totals"] and hist[-1]["mean_reward"]==rec["last_reward"]
        assert hist[-1]["speed_mae"]==rec["last_mae"]
        assert [e["update"] for e in hist if "checkpoint" in e]==CP
        for t, row in enumerate(hist,1):
            assert row["source"] == audit.source and row["update"]==t
            assert row["optimizer_steps"]==32*t and row["policy_decisions"]==16384*t
            assert row["physics_steps"]==1638400*t and row["feedback_steps"]==163840*t
            assert all(math.isfinite(row[k]) for k in METRICS)
            if t in CP:
                cp = row["checkpoint"]
                assert cp["sha256"]==r["files"][path+f"/update-{t:06d}.pt"]
        norm = [{k:v for k,v in row.items() if k not in HIDE} for row in hist]
        assert audit.typed(norm)==rec["state"]["log"]
        summary["progress"][ident] = dict(rows=len(hist), log=audit.typed(norm),
            first_reward=hist[0]["mean_reward"], first_mae=hist[0]["speed_mae"],
            last_32_reward=st.mean(x["mean_reward"] for x in hist[-32:]),
            last_32_mae=st.mean(x["speed_mae"] for x in hist[-32:]))
        if rec["seed"]==8013:
            serial=b"".join((json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n").encode() for x in norm)
            canonical=OUT/(rec["arm"]+".jsonl")
            if stage=="reference" and not canonical.exists():
                canonical.write_bytes(serial)
            if canonical.read_bytes()!=serial:
                # Preserve the mismatch for diagnosis before failing comparison.
                other=OUT/(stage+"."+rec["arm"]+".jsonl")
                if not other.exists():
                    other.write_bytes(serial)
                assert other.read_bytes()==serial, "changed divergence trace"
    for name,data in [(stage+".json",result),(stage+".audit.json",encoded(summary))]:
        output=OUT/name
        if output.exists():
            assert output.read_bytes()==data, "existing snapshot changed: "+name
        else:
            output.write_bytes(data)
    print(stage, "verified",len(r["records"])*512,"progress rows,",len(samples),"overlap samples")


def verify_stage(stage):
    w,l=stage_info(stage)
    p=OUT/(stage+".json")
    r=read(p)
    info=read(OUT/(stage+".audit.json"))
    m=r["metrics"]
    assert r["source"]==audit.source and audit.sha(p.read_bytes())==info["receipt"]["result"]
    assert info["receipt"]["id"]==r["id"]=="P04-dev-P8-v3-"+stage
    assert info["receipt"]["source"]==r["source"] and info["receipt"]["status"]==r["status"]
    assert r["protocol"]==audit.sha(PROTOCOL.read_bytes()) and not r["production"] and not r["automatic_switch"]
    assert r["stage"]==m["stage"]==info["stage"]==stage
    assert r["status"]=="trained" and m["clean"] and info["exit_code"]==0 and m["waves"]==1
    assert info["assets"] and all(x["size"]>0 and len(x["sha256"])==64 for x in info["assets"])
    assert m["workers"]==w and m["lanes"]==l and m["worlds"]==w*l*512
    assert m["policies"]==len(r["records"])==w*l and m["actions"]==w*l*BUDGET["actions"]
    assert len(info["rank_last_minus_release_s"])==w
    assert info["common_s"]==min(info["rank_last_minus_release_s"])
    assert m["steady_s"]==max(info["rank_last_minus_release_s"])
    assert math.isclose(info["common_s"]/m["steady_s"],m["minimum_overlap"])
    assert math.isclose(m["steady_rate"],w*l*511*16384/m["steady_s"],rel_tol=1e-12)
    assert math.isclose(m["inclusive_rate"],m["actions"]/m["wall_s"],rel_tol=1e-12)
    expected=[(s,a) for s in PLAN["long"]["seeds"] for a in ARMS][:w*l]
    assert [(v["seed"],v["arm"]) for v in r["records"]]==expected
    assert len(set(info["starts"].values()))==1 and len(info["starts"])==w*l
    assert len({v["actor_hash"] for v in r["records"]})==w*l
    for key,n in m["events"].items():
        assert sum(v["totals"][key] for v in r["records"])==n
    for v in r["records"]:
        key=v["arm"]+"-"+str(v["seed"])
        assert all(v[k]==n for k,n in BUDGET.items())
        assert v["hash"]==audit.typed(v["state"])
        assert v["state"]["log"]==info["progress"][key]["log"] and info["progress"][key]["rows"]==512
        assert v["final_sha"]==r["files"][v["path"]+"/update-000512.pt"]
        assert sorted(map(int,v["state"]["states"]))==CP
        assert all(set(x)==set(FIELDS) for x in v["state"]["states"].values())
        if v["seed"]==8013:
            alt=OUT/(stage+"."+v["arm"]+".jsonl")
            path=alt if alt.exists() else OUT/(v["arm"]+".jsonl")
            logs=[json.loads(x)for x in path.read_bytes().splitlines()]
            assert len(logs)==512 and audit.typed(logs)==v["state"]["log"]
            assert all(e["update"]==k and e["optimizer_steps"]==32*k for k,e in enumerate(logs,1))
            assert logs[-1]["totals"]==v["totals"]
            assert all(sum(e["counts"][k]for e in logs)==n for k,n in v["totals"].items())
            assert st.mean(e["speed_mae"] for e in logs[-32:])==info["progress"][key]["last_32_mae"]
    return r,info


def weight_evidence(stage,r):
    check=read(OUT/(stage+".weights.json"))
    assert check["stage"]==stage and check["weights_only"] and check["device"]=="cpu"
    assert check["seed"]==8013 and check["checkpoint_steps"]==CP
    assert check["verified_fields"]==list(FIELDS)
    files=check["sources"]
    assert len(files)==check["files"]==len(CP)*len(ARMS)
    assert check["fields"]==len(files)*len(FIELDS)
    assert check["bytes"]==sum(x["bytes"] for x in files.values())
    for v in r["records"]:
        if v["seed"]!=8013:continue
        for t in CP:
            key=v["path"]+f"/update-{t:06d}.pt"
            assert files[key]["file_sha256"]==r["files"][key]
            assert files[key]["typed_group_digest"]==audit.typed(v["state"]["states"][str(t)])


def report(stages):
    rows={s:verify_stage(s) for s in stages}
    ref,init=rows["reference"]
    base=ref["metrics"]
    summary={}
    for stage,(r,info) in rows.items():
        weight_evidence(stage,r)
        assert r["barrier"]==ref["barrier"]
        m=r["metrics"]
        assert info["device"]==init["device"] and info["torch"]==init["torch"]
        assert set(info["starts"].values())==set(init["starts"].values())
        anchors={x["arm"]:x for x in r["records"] if x["seed"]==8013}
        assert set(anchors)==set(ARMS)
        fields=cp_pairs=log_pairs=archives_equal=0
        for u in ref["records"]:
            v=anchors[u["arm"]]
            for key in ("actor_hash","state","hash","totals","first_warning","last_reward","last_mae"):
                assert v[key]==u[key],(stage,u["arm"],key)
            log_pairs+=info["progress"][u["arm"]+"-8013"]["rows"]
            for cp in CP:
                left=u["state"]["states"][str(cp)]
                right=v["state"]["states"][str(cp)]
                count=sum(left[k]==right[k]for k in FIELDS)
                fields+=count
                cp_pairs+=int(count==len(FIELDS))
                tag=f"/update-{cp:06d}.pt"
                archives_equal+=int(ref["files"][u["path"]+tag]==r["files"][v["path"]+tag])
        if stage!="reference":
            assert r["comparison"]["exact"] and r["comparison"]["anchor"]==8013
            for name,u in anchors.items():
                comp=r["comparison"]["comparisons"][name]
                assert comp["reference"]==comp["candidate"]==u["hash"]
                assert comp["exact"] and comp["same_initial"] and comp["same_logs"]
                assert comp["actor_equal"] and comp["state_deltas"]=={}
        summary[stage]=dict(policies=m["policies"],steady_rate=m["steady_rate"],
            inclusive_rate=m["inclusive_rate"],wall_s=m["wall_s"],
            steady_gain=m["steady_rate"]/base["steady_rate"],
            inclusive_gain=m["inclusive_rate"]/base["inclusive_rate"],
            wave_wall_ratio=m["wall_s"]/base["wall_s"],
            card_s_per_policy=m["wall_s"]/m["policies"],
            steady_rate_per_policy=m["steady_rate"]/m["policies"],
            saved_card_fraction=1-base["inclusive_rate"]/m["inclusive_rate"],
            matched_log_pairs=log_pairs,matched_checkpoint_pairs=cp_pairs,matched_fields=fields,
            identical_archives=archives_equal)
        if stage=="reference":
            for k in ["matched_log_pairs","matched_checkpoint_pairs","matched_fields","identical_archives"]:
                summary[stage].pop(k)
    return summary


def tables(stages):
    """Data products are generated only after the independent input checks."""
    def table(records):
        buf=io.StringIO()
        out=csv.DictWriter(buf,fieldnames=list(records[0]),lineterminator="\n")
        out.writeheader()
        out.writerows(records)
        return buf.getvalue().encode()
    snapshot=report(stages)
    records=[]
    for s in stages:
        r=read(OUT/(s+".json"))
        m=read(OUT/(s+".audit.json"))
        for u in r["records"]:
            d=m["progress"][u["arm"]+"-"+str(u["seed"])]
            records.append(dict(stage=s,seed=u["seed"],arm=u["arm"],path=u["path"],
                paired=int(u["seed"]==8013),final_speed_mae=u["last_mae"],final_reward=u["last_reward"],
                mean_speed_mae_481_512=d["last_32_mae"],mean_reward_481_512=d["last_32_reward"],
                **{k:u["totals"][k]for k in ("partial","complete","falls","joint_limit_events","warn_linesearch",
                                             "warn_solver","warn_other","exchange_events","locked_windows")},
                actor_sha256=u["actor_hash"],training_signature=u["hash"]))
    windows=[]
    for arm in ARMS:
        logs=[json.loads(line)for line in (OUT/(arm+".jsonl")).read_bytes().splitlines()]
        for i in range(0,512,32):
            seq=logs[i:i+32]
            windows.append(dict(seed=8013,arm=arm,first=i+1,last=i+32,
                **{k:st.mean(x[k]for x in seq) for k in METRICS},
                **{k:sum(x["counts"][k]for x in seq) for k in ("falls","complete","partial","warn_linesearch",
                                                               "exchange_events","locked_windows")}))
    return {"summary.json":encoded(snapshot),"runs.csv":table(records),"windows_8013.csv":table(windows)}


def main():
    if not __debug__:
        raise RuntimeError("assertions required")
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--collect",choices=STAGES)
    ap.add_argument("--export",action="store_true",help="regenerate summary and tables from sealed inputs")
    args=ap.parse_args()
    if args.collect:
        OUT.mkdir(exist_ok=True,parents=True)
        collect(args.collect)
        return
    stages=[s for s in STAGES if (OUT/(s+".json")).is_file()]
    assert "long-F" in stages and "reference" in stages
    products=tables(stages)
    for name,data in products.items():
        if args.export:
            (OUT/name).write_bytes(data)
        else:
            assert (OUT/name).read_bytes()==data, name+" differs; inspect before regenerating"
    print(products["summary.json"].decode(),end="")


if __name__=="__main__":
    main()
