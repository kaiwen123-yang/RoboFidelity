"""CPU-only end-to-end receipt rehearsal against old full waves, no training."""
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"scripts")]
from robofidelity import joint20 as study
from tools import rf_behavior_eval as score
from tools import rf_joint_queue as queue
from tools.rf_world_state import check, load, save, digest


def run(root):
    old = root.parent/"behave18"
    waves = sorted((old/"analysis").glob("c0[12]-*.json"))
    check(len(waves)==26, "incomplete old screen")
    summary = {}
    for f in waves:
        name = f.stem
        base = load(f)
        record = old/"records"/f.name
        check(digest(record)==base["train"],"old record changed")
        data = load(record)
        values = {}
        for u in study.POINTS:
            source = old/"scores"/f"{name}-{u}.json"
            reference = base["scores"][str(u)]
            check(digest(source)==reference["score"], "E12 digest")
            row = score.summarize(load(source),data,u)
            check({str(k):v for k,v in row.items()}==reference["rows"],"control counts")
            values[u] = row
        q = study.endpoints(values)
        check(all(q[k]==base[k] for k in ("final_hits","pass_rate","fall_rate")), "terminal metrics")
        summary[name] = dict(verified=digest(f),**q)
    comparisons = {k:queue.compare(root,study.SMOKE[0],k) for k in study.SMOKE[1:]}
    check(all(v["exact"] for v in comparisons.values()),"PPO drift")
    save(root/"results/recheck.json",dict(schema="rf.joint.audit.1",code=digest(__file__),
         plan=digest(root/"plan.json"),waves=summary,full_evals=len(waves)*8,learner_scores=len(waves)*64,
         matched=comparisons,scope="existing screen and two-update integration; no new E12 success"))
    print("verified",len(waves),"old waves and",len(comparisons),"new equivalences")


if __name__=="__main__":
    check(os.environ.get("CUDA_VISIBLE_DEVICES")=="-1" and os.environ.get("CODEX_HOOK")=="0","CPU")
    run(Path(sys.argv[1]))
