"""One-shot read-only import of the historical Go2 stopping evaluations.

Run from a local workstation with NumPy, gh, a local Git copy of the baseline,
and (only for --shared) the historical SSH host. No remote programs or jobs
are submitted. Existing evidence must be identical on every re-import.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import io
import json
import os
from pathlib import Path
import subprocess
import tarfile
import time
from urllib.request import Request, urlopen

import numpy as np

from long_results import ARMS, OUT, POOL, audit, encoded

DEST = OUT / "control"
PANELS = ("now", "lag30", "straight")
PAIRS = [(a, p) for a in ARMS for p in PANELS]
REV = "d3ffca81b7d596adde889909c1f026274239de71"
TRAIN = "cb492185223528d1cd6bb95f3f61f1c129f7e9f2"
CASES = ("world group stop restart first reason full before settled dense_settled speed "
         "progress position_ok post_switch_count exchange_joint pre_position_m "
         "post_position_m post_work_J full_work_J").split()
SIGNAL = "pre_m post_m pre_target_m post_target_m stop_net_m track_mae_m_s".split()
WANTED = ("score/cases.npz", "score/e11_signal_cases.npz", "summary.json")


def keep(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists():
        assert path.read_bytes() == data, path
    else:
        with path.open("xb") as f:
            f.write(data)


def rows(arm, panel, buf):
    with np.load(io.BytesIO(buf[WANTED[0]]), allow_pickle=False) as cases, \
            np.load(io.BytesIO(buf[WANTED[1]]), allow_pickle=False) as sig:
        for k in ("world", "first", "stop", "restart", "dense_settled", "progress", "speed"):
            np.testing.assert_array_equal(cases[k], sig[k])
        cols = {k: cases[k] for k in CASES}
        cols.update({k: sig[k] for k in SIGNAL})
        np.testing.assert_array_equal(cols["world"], np.arange(64, 384))
        assert all(x.shape == (320,) for x in cols.values())
        return [[arm, panel, *(int(x) if isinstance(x, np.bool_) else x.item() for x in row)]
                for row in zip(*cols.values())]


def save_cases(name, samples, evidence):
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(["arm", "panel", *CASES, *SIGNAL])
    assert len(samples) == 3840 and len(evidence) == 12
    writer.writerows(samples)
    b = out.getvalue().encode()
    keep(DEST / (name + ".csv"), b)
    keep(DEST / (name + ".json"), encoded(dict(csv_sha256=audit.sha(b), results=evidence)))


def suffix(asset):
    # Uncompressed releases have the small scores and member ledger at the end.
    size = asset["size"]
    start = size - 2 * 1024**2
    req = Request(asset["browser_download_url"], headers={
        "Range": f"bytes={start}-{size-1}", "Accept-Encoding": "identity"})
    with urlopen(req, timeout=40) as r:
        assert r.status == 206 and r.headers["Content-Range"] == f"bytes {start}-{size-1}/{size}"
        buf = r.read(size - start + 1)
        assert len(buf) == size - start
    # Only read bytes. Never extract paths or deserialize object arrays.
    members = {}
    for i in range(0, len(buf), 512):
        if buf[i+257:i+262] != b"ustar":
            continue
        try:
            info = tarfile.TarInfo.frombuf(buf[i:i+512], "utf8", "strict")
        except tarfile.HeaderError:
            continue
        if info.isfile():
            assert info.name not in members
            members[info.name] = buf[i+512:i+512+info.size]
    ledger, = [v for k, v in members.items() if k.endswith("members.json")]
    proofs = {r["path"]: r for r in json.loads(ledger)}
    return members, proofs


def old(repo):
    def csv_at(file):
        rel = "results/terrain_memory/p08/iros_review/evidence/" + file
        b = subprocess.check_output(["git", "-C", str(repo), "show", REV + ":" + rel])
        if file == "all_panels.csv":
            keep(DEST / "historical-panels.csv", b)
        return list(csv.DictReader(io.StringIO(b.decode())))

    tab = {(x["arm"], x["panel"]): x for x in csv_at("all_panels.csv") if x["seed"] == "8013"}
    curves = [x for x in csv_at("learning.csv") if x["seed"] == "8013"]
    sources = {x["job"]: x for x in csv_at("sources.csv")}
    tag = "p04-dev-" + TRAIN[:12]
    assets = json.loads(audit.command(["gh", "api", "repos/kaiwen123-yang/MCP-RL/releases/tags/" + tag]))
    by_name = {x["name"]: x for x in assets["assets"]}

    def fetch(pair):
        arm, panel = pair
        job = f"P04-dev-P8-e-{arm}-8013-{panel}"
        ref = sources[job]
        a = by_name[job + "-0000.tar"]
        assert ref["url"] == a["browser_download_url"] and a["size"] == int(ref["size"])
        assert a["state"] == "uploaded" and a["digest"] == "sha256:" + ref["sha256"]
        for attempt in range(3):
            try:
                members, hashes = suffix(a)
                break
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(1 + attempt)
        buf = {}
        for rel in (*WANTED, "result.json"):
            path = f"MCP-RL-p04-{TRAIN[:12]}/work/p04/{job}/{rel}"
            buf[rel] = members[path]
            assert audit.sha(buf[rel]) == hashes[path]["sha256"] and len(buf[rel]) == hashes[path]["bytes"]
        r = json.loads(buf["result.json"])
        s = json.loads(buf["summary.json"])
        assert r["source"] == TRAIN and r["status"] == "scored" and r["id"] == job
        assert r["stops"] == s["stops"]
        for k, v in tab[pair].items():
            assert str(r[k] if k in r else s["stops"][k]) == v, k
        sig, = {(x["signature"], x["actor_hash"]) for x in curves if x["arm"] == arm}
        meta = dict(asset_id=a["id"], url=ref["url"], size=a["size"], sha256=ref["sha256"],
                    members={k: audit.sha(v) for k, v in buf.items()}, signature=sig[0], actor_hash=sig[1],
                    **{k: r[k] for k in ("source", "id", "initial_sha256", "schedule_sha256",
                                         "matrix", "checkpoint", "at", "training_record")})
        print("Verified", job, flush=True)
        return rows(arm, panel, buf), dict(meta, stops=s["stops"], all384=s["all384"])

    evidence, samples = {}, []
    with ThreadPoolExecutor(max_workers=3) as pool:
        for pair, (rs, result) in zip(PAIRS, pool.map(fetch, PAIRS)):
            samples.extend(rs)
            evidence["-".join(pair)] = result
    save_cases("historical", samples, evidence)
    keep(DEST / "historical-training.json", encoded(dict(commit=REV, windows=curves)))


def old_training():
    doc = json.loads(audit.command(["gh", "api", "repos/kaiwen123-yang/MCP-RL/releases/tags/p04-dev-" + TRAIN[:12]]))
    by_name = {x["name"]: x for x in doc["assets"]}

    def fetch(arm):
        job = f"P04-dev-P8-fit-{arm}-8013"
        asset = by_name[job + "-0000.tar"]
        size = asset["size"]
        assert size < 10_000_000 and asset["state"] == "uploaded"
        with urlopen(asset["browser_download_url"], timeout=45) as f:
            data = f.read(size + 1)
        assert len(data) == size and "sha256:" + audit.sha(data) == asset["digest"]
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:") as archive:
            base = f"MCP-RL-p04-{TRAIN[:12]}/work/p04/{job}/"
            def get(k):
                return archive.extractfile(base + k).read()
            result = get("result.json")
            r = json.loads(result)
            start = json.loads(get("start.json"))
            h = [json.loads(x) for x in get("progress.jsonl").splitlines()]
            assert r["source"] == TRAIN and r["id"] == job and r["actual_arm"] == arm
            assert len(h) == 512 and all(x["update"] == i for i, x in enumerate(h, 1))
            assert r["checkpoint"]["sha256"] == audit.sha(get("update-000512.pt"))
            print("Verified", job, flush=True)
            keys = "initial_sha256 schedule_sha256 signature actor_hash optimizer_steps physics_steps".split()
            return dict(asset_id=asset["id"], url=asset["browser_download_url"], sha256=audit.sha(data),
                        size=size, checkpoint=r["checkpoint"]["sha256"], result=audit.sha(result),
                        initial_state_sha256=start["initial_state_sha256"], **{k:r[k] for k in keys},
                        first={k:h[0][k] for k in ("speed_mae", "grad_norm", "actor_delta")},
                        last32_mae=sum(x["speed_mae"] for x in h[-32:])/32,
                        falls=sum(x["counts"]["falls"] for x in h))

    with ThreadPoolExecutor(max_workers=2) as pool:
        keep(DEST / "historical-starts.json", encoded(dict(zip(ARMS, pool.map(fetch, ARMS)))))


def receipts():
    raw = audit.raw("""show accepted/panel-*.json ../P04-dev-P8-v3-panel-*/result.json
show "$pool"/P04-dev-P8-v3-panel-*.json""")
    proof = {}
    for a, p in PAIRS:
        stage = f"panel-{a}-{p}"
        job = "P04-dev-P8-v3-" + stage
        ticket = raw[f"{POOL}/{job}.json"]
        result = raw[f"../{job}/result.json"]
        receipt = json.loads(raw["accepted/" + stage + ".json"])
        assert receipt["lease"] == audit.sha(ticket) and receipt["result"] == audit.sha(result)
        t = json.loads(ticket)
        assert t["exit_code"] == 0 and t["state"] == "ended" and t["job"] == job
        proof[stage] = dict(receipt=receipt, state=t["state"], exit_code=t["exit_code"])
    keep(DEST / "receipts.json", encoded(proof))


def scores():
    raw = audit.raw("""show accepted/panel-*.json ../P04-dev-P8-v3-panel-*/result.json
show ../P04-dev-P8-v3-panel-*/reference/summary.json""")
    base = "../P04-dev-P8-v3-"
    # One SSH stream of only the two small score files per panel, parsed locally.
    folders = {pair: base + "panel-" + "-".join(pair) + "/reference/" for pair in PAIRS}
    paths = [v + k for v in folders.values() for k in WANTED[:2]]
    script = audit.prefix + "\nfor f in " + " ".join(paths) + '; do stat -c %s -- "$f"; cat -- "$f"; done\n'
    payload = io.BytesIO(audit.command(["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=12",
                         os.environ["RF_LEGACY_SSH_HOST"], "export CODEX_HOOK=0; bash -s"], script))
    evidence, samples = {}, []
    for (arm, panel), folder in folders.items():
        key = arm + "-" + panel
        b = raw[base + "panel-" + key + "/result.json"]
        assert audit.sha(b) == json.loads(raw["accepted/panel-" + key + ".json"])["result"]
        result = json.loads(b)
        assert result["source"] == audit.source and result["status"] == "scored"
        keep(OUT / f"panel-{key}.json", b)
        buf = {k: payload.read(int(payload.readline())) for k in WANTED[:2]}
        buf["summary.json"] = raw[folder + "summary.json"]
        for file, b in buf.items():
            assert audit.sha(b) == result["files"]["reference/" + file]
        summary = json.loads(buf["summary.json"])
        for k in ("stops", "all384"):
            assert summary[k] == result["scores"]["reference"][k]
        samples.extend(rows(arm, panel, buf))
        evidence[key] = dict(matrix=result["scores"]["reference"]["matrix"],
                             members={k:audit.sha(b) for k, b in buf.items()})
    assert not payload.read()
    save_cases("shared", samples, evidence)
    print("Verified score inputs")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--historical", type=Path, metavar="MCP_RL_CHECKOUT")
    group.add_argument("--shared", action="store_true")
    args = parser.parse_args()
    if args.historical:
        old(args.historical)
        old_training()
    else:
        receipts()
        scores()
