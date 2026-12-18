"""Contrast the first eight actual updates after a shared prefix. No policy scoring."""
import argparse
from pathlib import Path
import statistics as st
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools")]
from robofidelity.stages import PARENTS,SEEDS,expected_steps
from robofidelity.six import digest
from tools.rf_stage_audit import check_blocks,design,old_record
from tools.rf_six_campaign import check,load
from tools.rf_six_export import save,FIELDS,read_rows
from tools.rf_stage_report import SWITCH

ARMS=tuple(a for a,b,c in SWITCH)


def compare(root,arm):
    design(root)
    parent,cut=PARENTS[arm]
    end=cut+8
    current=root/"full"/arm
    old=root.parent/"six/full"/parent
    source=old_record(root,parent)
    checkpoint=root/"checks"/f"{arm}-{cut}.json"
    proof=load(checkpoint)
    check(proof["method"]==arm and proof["update"]==cut and proof["run"]==digest(current/"run.json")
          and proof["design"]==digest(root/"design.json"),"wrong boundary receipt")
    rows=read_rows(current/"blocks.jsonl",end)
    check_blocks(arm,rows)
    metrics=(*FIELDS,"actor_loss","critic_loss","auxiliary_loss")
    paired={}
    for seed in map(str,SEEDS):
        x=proof["learners"][seed]
        check(x["prefix"]["end"]==cut and not x["prefix"]["unequal_records"]
              and not x["prefix"]["different_actors"],"different trajectory before switch")
        ck=x["checkpoints"][str(cut)]
        check(ck["actor"]==source["learners"][seed]["checkpoints"][str(cut)]["actor"] and
              ck["checkpoint"]==digest(current/seed/f"update-{cut:06d}.pt"),"boundary policy")
        a=read_rows(current/seed/"progress.jsonl",end)
        b=read_rows(old/seed/"progress.jsonl",end)
        check(all(all(i[k]==j[k] for k in (*metrics,"counts","physics_steps")) for i,j in
                  zip(a[:cut],b[:cut],strict=True)),"boundary logs")
        for u in range(cut,end):
            for k in ("update","policy_decisions","feedback_steps","optimizer_steps"):
                check(a[u][k]==b[u][k],"different action clock")
            check(a[u]["physics_steps"]==expected_steps(arm,u+1) and
                  b[u]["physics_steps"]==expected_steps(parent,u+1),"physics steps")
        paired[seed]=dict(actor=ck["actor"],
            first_change=next((u+1 for u in range(cut,end) if any(a[u][k]!=b[u][k] for k in metrics)),None),
            after_minus_parent={k:st.mean(i[k]-j[k] for i,j in zip(a[cut:],b[cut:],strict=True)) for k in metrics},
            falls=[sum(i["counts"]["falls"] for i in seq[cut:]) for seq in (a,b)],
            warnings=[sum(i["counts"]["warn_any"] for i in seq[cut:]) for seq in (a,b)])
    return dict(schema="rf.stage.switch.v1",arm=arm,reference=parent,update=cut,end=end,
            receipt=digest(checkpoint),audit=digest(__file__),same_prefix_pairs=cut*8,
            window=[dict(update=i["update"],fine=i["block"]["quota"],physics=i["physics_per_lane"],
                         process_s=i["from_process_s"]) for i in rows[cut-1:end]],learners=paired,
            warning="Training dynamics only. Wait for independent E12 evaluation.")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("arm",choices=ARMS)
    cli.add_argument("out",type=Path)
    a=cli.parse_args()
    save(a.out,compare(a.root,a.arm))
