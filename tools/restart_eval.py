"""Local WSL evaluation only. Four treatments, three fresh plants per treatment.

No training, no W61 jobs, no changes to historical sources. The two kinds of
path remapping point to the exact mesh files of the verified Go2 bundle.
"""
import argparse
from datetime import datetime, timezone, timedelta
import fcntl
import gc
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
from unittest.mock import patch

import numpy as np
import torch
from p02x import resident

ROOT = Path(__file__).resolve().parents[1]
BASE = Path(os.environ["RF_FIXTURE_ROOT"]).resolve()
assert __debug__ and "microsoft" in os.uname().release.lower() and resident.ROOT.parent == BASE
assert os.environ["CODEX_HOOK"] == "0" and os.environ["W61_SLOTS"] == "local-dev-5080"
resident.OLD = BASE / "MCP-RL-p01-runtime"
from p02x import gpu, rigid_train
from p03 import e11_work
from p03.cmd_common import check_job
from p07 import panel
from p08 import v3_validate

PLAN = json.loads((ROOT / "data/v3_long/control/restart_diagnostic.json").read_bytes())["proposed_only"]
JOBS = {j["train"]:j for j in PLAN["jobs"]}
CROSS = [("stock","fixed"), ("fixed","stock"), ("stock","stock"), ("fixed","fixed")]
ORDER = [CROSS, list(reversed(CROSS)), [CROSS[i] for i in (1,3,0,2)]]
TZ = timezone(timedelta(hours=8))
serialize = gpu.ET.tostring
model_class = gpu.mj.MjModel


def now():
    return datetime.now(TZ).isoformat(timespec="seconds")


def sha(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def paths(xml):
    return xml.replace("/root/autodl-tmp/MCP-RL/work/assets/go2/", str(BASE) + "/MCP-RL/work/assets/go2/")


def xml_string(*args, **kwargs):
    x = serialize(*args, **kwargs)
    return paths(x) if isinstance(x, str) else x


class WorkModel:
    @staticmethod
    def from_xml_path(file):
        assert Path(file) == e11_work.XML
        return model_class.from_xml_string(paths(Path(file).read_text()))


def identity(train):
    job = JOBS[train]
    pt = ROOT / "local/restart" / (train + ".pt")
    assert sha(pt) == job["checkpoint_sha256"]
    c = torch.load(pt, weights_only=True, map_location="cpu")
    h = hashlib.sha256()
    for k, v in sorted(c["actor"].items()):
        h.update(k.encode())
        h.update(v.contiguous().numpy().tobytes())
    assert h.hexdigest() == job["actor_hash"]
    assert c["arm"] == "keep_avg" and c["seed"] == PLAN["seed"] and c["update"] == PLAN["update"]
    assert c["protocol"]["P08_treatment"] == PLAN["arm"]
    return pt, dict(checkpoint_arm=c["arm"], checkpoint=sha(pt), seed=c["seed"], source=c["source_files"]["source"],
                    train_source=c["source_files"], schedule_sha256=c["schedule_sha256"],
                    initial_sha256=c["initial_sha256"], updates=0, arm=PLAN["arm"], panel=PLAN["panel"])


def evaluate(train, solver, repeat, out, info):
    pt, meta = identity(train)
    run = f"{train}-{solver}-{repeat}"
    result = out / (run + ".json")
    if result.exists():
        prev = json.loads(result.read_bytes())
        assert prev["info"] == info and prev["id"] == run and prev["checkpoint"] == sha(pt)
        assert prev["matrix"] == PLAN["matrix_sha256"] and prev["solver"] == solver
        print("Previously verified", run)
        return
    start = time.perf_counter()
    when = now()
    print(when, "START", run, flush=True)
    with tempfile.TemporaryDirectory(prefix="rf-eval-") as tmp:
        rec = Path(tmp) / "recordings"
        rec.mkdir()
        # Only the transient NPZ compression changes. All values and scoring stay native.
        with patch.object(gpu.ET, "tostring", xml_string), patch.object(np, "savez_compressed", np.savez), \
                v3_validate.mode(solver):
            raw = panel.ref.simulate("keep_avg", PLAN["panel"], check_job("track",7321), pt, rec, meta)
        assert raw["ok"] and raw["requested"] == 384 and raw["new_native_steps"] == 23040000
        assert raw["metrics"]["matrix_sha256"] == PLAN["matrix_sha256"]
        assert raw["native_sha"] == sha(rec/"native500.npz")
        assert raw["metrics"]["artifact_sha256"] == sha(rec/"commands.npz")
        print(now(), "SCORING", run, flush=True)
        sc = Path(tmp) / "score"
        with patch.object(gpu.mj, "MjModel", WorkModel):
            summary = panel.locked_score(rec, sc)
        fields = ("world", "first", "reason", "full", "before", "speed", "progress", "dense_settled",
                  "position_ok", "post_switch_count", "exchange_joint", "post_position_m", "post_work_J")
        with np.load(sc/"cases.npz", allow_pickle=False) as z:
            assert z["world"].tolist() == list(range(64,384))
            cases = {k:[None if isinstance(x, float) and not np.isfinite(x) else x for x in z[k].tolist()]
                     for k in fields}
        with np.load(rec/"native500.npz", allow_pickle=False) as z:
            traces = {k:hashlib.sha256(np.ascontiguousarray(z[k])).hexdigest()
                      for k in ("qpos","qvel","fz","normalized_actor")}
            first = hashlib.sha256(np.ascontiguousarray(z["normalized_actor"][0])).hexdigest()
        assert sum(cases["exchange_joint"]) == summary["stops"]["exchange_joint"]
        item = dict(id=run, info=info, train=train, solver=solver, repeat=repeat, started=when, ended=now(),
                    checkpoint=sha(pt), actor=JOBS[train]["actor_hash"], training_source=meta["source"],
                    matrix=raw["metrics"]["matrix_sha256"], steps=raw["new_native_steps"], panel=PLAN["panel"],
                    seed=meta["seed"], updates=0, all384=summary["all384"], stops=summary["stops"],
                    by_group=summary["by_group"], cases=cases, trace_sha256=traces, first_action=first,
                    obs_verified=raw["obs_verified"], target_max_rad=raw["max_target_error_rad"],
                    loop_s=raw["metrics"].get("wall_s"), elapsed_s=time.perf_counter()-start)
        buf = (json.dumps(item, allow_nan=False, sort_keys=True) + "\n").encode()
        temp = result.with_suffix(".tmp")
        temp.write_bytes(buf)
        temp.replace(result)
        print(now(), "DONE", run, item["stops"]["exchange_joint"], item["all384"], round(item["elapsed_s"],1), flush=True)
    gc.collect()
    torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--limit", type=int, default=12, choices=range(1,13))
    args = parser.parse_args()
    lock = (BASE / "local-5080.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    torch.set_num_threads(1)
    gpu.wp.config.kernel_cache_dir = os.environ["WARP_CACHE_PATH"]
    gpu.wp.config.quiet = True
    device = torch.cuda.get_device_name()
    assert "5080" in device
    assert gpu.mj.__version__ == gpu.mw.__version__ == "4.0.0" and gpu.wp.__version__ == "1.20.0"
    assert rigid_train.qualification()["passed"]
    with patch.object(gpu.mj, "MjModel", WorkModel):
        _, _, xml_sha = e11_work.model()
    info = dict(gpu=device, torch=str(torch.__version__), warp=gpu.wp.__version__, mujoco=gpu.mj.__version__,
                mjwarp=gpu.mw.__version__, numpy=np.__version__, xml=xml_sha, driver_sha256=sha(Path(__file__)))
    args.output.mkdir(exist_ok=True, parents=True)
    items = [(a,b,i) for i,r in enumerate(ORDER,1) for a,b in r]
    for train, solver, repeat in items[:args.limit]:
        evaluate(train, solver, repeat, args.output, info)


if __name__ == "__main__":
    main()
