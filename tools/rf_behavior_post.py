"""Continue independent CPU analysis after the first evaluator handoff, including earlier probes."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools")]
from tools import rf_behavior_shadow as shadow,rf_behavior_review as review
from tools.rf_behavior_probe_report import summarize
from tools.rf_world_state import check,digest,save,load


def probes(root,rc):
    plan=load(root/"design.json")
    done={}
    errors=[]
    while True:
        stopped=rc.is_file() and rc.stat().st_size>0
        for f in sorted((root/"run").glob("*/forecast-*.json")):
            wave=f.parent.name
            step=int(f.stem.split("-")[1])
            if step not in shadow.ANCHORS or wave not in plan["waves"]:continue
            name=f"{wave}-probe{step}"
            if name in done or name in errors:continue
            try:
                check(load(f)["step"]==step,"forecast id")
                zipfile=root/"bundles"/(name+".zip")
                manifest=zipfile.with_suffix(".json")
                if not manifest.exists():shadow.run(root,wave,step)
                summary=summarize(root,zipfile,wave,step)
                check(summary["archive"]==load(manifest)["sha256"],"probe transfer")
                check(all(row["checkpoint"]==load(f)["rows"][s]["checkpoint"] for s,row in summary["seeds"].items()),
                      "probe checkpoint")
                out=root/"checks"/(name+".json")
                if not out.exists():save(out,summary)
                check(load(out)==summary,"probe report drift")
                done[name]=dict(summary=digest(out),archive=summary["archive"],results=summary["results"])
                print(time.time(),"probe verified",name,digest(out),flush=True)
            except Exception:
                errors.append(name)
                traceback.print_exc()
        if stopped or time.time()>plan["latest_planned"]+86400:break
        time.sleep(25)
    return done,errors


def run(root):
    rc=root.parent/"log/rfb_relay.rc"
    handoff=root/"evaluation/handoff.json"
    check(handoff.exists() and (root/"shadow/complete.json").exists(),"missing handoff")
    with ThreadPoolExecutor(max_workers=1) as pool:
        tasks=pool.submit(probes,root,rc)
        def finish():
            done,errors=tasks.result()
            expected={f"{w}-probe{u}" for w in load(root/"finished.json")["waves"] for u in shadow.ANCHORS}
            return dict(probe_summaries=done,probe_errors=errors,missing_probes=sorted(expected-set(done)),
                        handoff=load(handoff),first_shadow=digest(root/"shadow/complete.json"),post=digest(__file__))
        review.follow(root,rcfile=rc,supplement=finish)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    a=cli.parse_args()
    check(__debug__ and os.getenv("CUDA_VISIBLE_DEVICES")=="-1" and os.getenv("CODEX_HOOK")=="0","CPU only")
    run(a.root.resolve())
