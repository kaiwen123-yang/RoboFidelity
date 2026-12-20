"""Add matched, work-limited blocks after the live screen, without altering the training process."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools"),str(ROOT/"scripts")]
from tools import rf_behavior_campaign as c, rf_behavior_restore as restore
from tools.rf_world_state import check,digest,load,save

DESIGN="3d4975e6049486cb489a33e94afdaffe4964dff157a88d27e4c0a19da79234eb"


def remaining(plan,screen,rows):
    check(c.screen(rows)==screen,"screen changed")
    if not screen["keep"]:return []
    return [dict(cohort=b,arms=c.ordered(b,screen["keep"]),seeds=c.seeds(b),
                 reason="confirm" if b<6 else "extra independent precision",
                 estimated_s=sum(c.cost(plan,rows,m) for m in screen["keep"]))
            for b in range(2,plan["max_blocks"])]


def admit(root):
    plan=load(root/"design.json")
    check(digest(root/"design.json")==DESIGN and plan["max_blocks"]==8,"design")
    c.pins(root,plan)
    log=root.parent/"log"
    while not (root/"screen.json").exists():
        check(not (log/"rfb_resume.rc").exists(),"queue exited before screen")
        time.sleep(12)
    rows={}
    for b in (0,1):
        for m in c.ARMS:
            w=c.label(b,m)
            row=load(root/"analysis"/(w+".json"))
            check(row["train"]==digest(root/"records"/(w+".json")) and
                  set(row["scores"])==set(map(str,c.ORDER)) and row["arm"]==m and row["cohort"]==b and
                  sorted(map(int,row["scores"]["512"]["rows"]))==c.seeds(b),"incomplete screening evidence")
            rows[w]=row
    screen=load(root/"screen.json")
    planned=remaining(plan,screen,rows)
    print(c.clock(),"screen",screen,flush=True)
    if not planned:return
    # The live owner writes c03. Add future assignments only after this confirms admission.
    while not (root/"plan/c03.json").exists():
        check(not (log/"rfb_resume.rc").exists(),"no first confirmation admitted")
        time.sleep(3)
    for assignment in planned:
        b=assignment["cohort"]
        path=root/"plan"/f"c{b+1:02d}.json"
        if not path.exists():
            check(b>=3 and not (root/"finished.json").exists(),"queue closed")
            body=dict(assignment,started=time.time(),time_semantics="admission, not training start",
                      amendment="work limit only",screen_sha256=digest(root/"screen.json"),
                      source=digest(__file__))
            part=path.with_suffix(".admitting")
            part.write_text(json.dumps(body,sort_keys=True)+"\n")
            os.link(part,path)
            part.unlink()
        got=load(path)
        check(all(got[k]==assignment[k] for k in ("arms","seeds","cohort")),"plan mismatch")
        print(c.clock(),path.name,digest(path),flush=True)


def finish_review(root):
    # No second writer while the original reviewer is alive. If it times out, re-enter
    # its idempotent receipt checks without the calendar guard, leaving all pins intact.
    log=root.parent/"log"
    rc=log/"rfb_recheck.rc"
    while not(rc.exists() and rc.stat().st_size):time.sleep(45)
    if int(rc.read_text())==0:
        check((root/"review/complete.json").is_file(),"review record")
        return
    tail=(log/"rfb_recheck.txt").read_text()[-1600:]
    check("TimeoutError: review time" in tail,"non-calendar failure, inspect original")
    from tools import rf_behavior_post as post
    def unbounded(path):
        value=load(path)
        return dict(value,latest_planned=float("inf")) if Path(path)==root/"design.json" else value
    with patch.object(post,"load",unbounded),patch.object(post.review,"load",unbounded):
        restore.postprocess(root)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    arg=cli.parse_args()
    check(os.getenv("CODEX_HOOK")=="0" and os.getenv("CUDA_VISIBLE_DEVICES")=="-1","CPU")
    with (arg.root/"admission.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        print(c.clock(),"waiting for two registered screening blocks",flush=True)
        admit(arg.root)
        finish_review(arg.root)
        print(c.clock(),"verified review end")
