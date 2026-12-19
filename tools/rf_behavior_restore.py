"""Resume the registered campaign without changing its pinned sources or earlier exit receipts."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import sys
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools"),str(ROOT/"scripts")]
from robofidelity.behavior import ENDPOINTS
from tools import rf_behavior_campaign as campaign,rf_behavior_receipt as receipt
from tools.rf_world_state import check,digest,load


def validate(root):
    plan=load(root/"design.json")
    campaign.pins(root,plan)
    check(receipt.campaign is campaign and set(ENDPOINTS)=={"high","loose","coarse"},"campaign identity")
    check(digest(receipt.__file__)==load(root/"evaluation/handoff.json")["adapter"],"receipt adapter")
    first,second="c01-high","c01-N_event"
    check(load(root/"analysis"/(first+".json"))["train"]==digest(root/"records"/(first+".json")),"baseline")
    records=[]
    for w in (first,second):
        check((root/"records"/(w+".json")).is_file(),"missing completed training")
        rec=campaign.train(root,w,plan)
        receipt.verify(root,w,rec)
        records.append(rec)
    check(all(v["init"]==records[1]["learners"][s]["init"] for s,v in records[0]["learners"].items()),
          "unmatched baseline")
    print(campaign.clock(),"validated two existing training archives",digest(__file__),flush=True)


def resume(root):
    validate(root)
    # run_wave references ENDPOINTS without importing it. Resolve that name only.
    with patch.object(campaign,"ENDPOINTS",ENDPOINTS,create=True):
        receipt.resume(root)


def postprocess(root):
    from tools import rf_behavior_post as post
    receipt_path=root.parent/"log/rfb_resume.rc"
    check(os.getenv("CUDA_VISIBLE_DEVICES")=="-1","CPU only")
    with ThreadPoolExecutor(max_workers=1) as pool:
        task=pool.submit(post.probes,root,receipt_path)
        def finish():
            done,errors=task.result()
            expected={f"{w}-probe{u}" for w in load(root/"finished.json")["waves"] for u in post.shadow.ANCHORS}
            return dict(probe_summaries=done,probe_errors=errors,missing_probes=sorted(expected-set(done)),
                        handoff=load(root/"evaluation/handoff.json"),first_shadow=digest(root/"shadow/complete.json"),
                        post=digest(post.__file__),launcher=digest(__file__))
        post.review.follow(root,rcfile=receipt_path,supplement=finish)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("mode",choices=("check","resume","post"))
    a=p.parse_args()
    check(__debug__ and os.getenv("CODEX_HOOK")=="0" and not os.getenv("W61_SLOTS"),"isolated")
    {"check":validate,"resume":resume,"post":postprocess}[a.mode](a.root.resolve())
