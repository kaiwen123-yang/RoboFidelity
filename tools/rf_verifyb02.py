"""Read back the prespecified conditional block. Never pool it with the selection block."""
from pathlib import Path

from tools import rf_second02 as stage,rf_delivery02 as audit
from tools.rf_drift29 import receipt
from tools.rf_pool import read,write,sha,check


def jobs(root):
    plan={}
    for name in stage.CHAIN:
        source=root.parent/name
        h=sha(source/"plan.json")
        check(h==read(source/"registration.json")["plan"],"conditional source")
        plan["read-"+name]=dict(kind="read",cpu=True,batch=name,fp=h,
                                hold=[f"../{name}/lanes-complete.json#plan","==",h])
    plan["report"]=dict(kind="summary",cpu=True,after=list(plan))
    return plan


def measure(root,folder,j):
    if j["kind"]=="read":
        base=root.parent/j["batch"]
        end=read(base/"lanes-complete.json")
        check(end["plan"]==j["fp"]==sha(base/"plan.json"),"terminal handoff")
        if end["states"]["admit"]!="done":
            z=read(base/"receipts/admit.json") if end["states"]["admit"]=="negative" else {}
            check(not z or z["plan"]==j["fp"],"negative binding")
            result=dict(eligible=True,ran=False,methods={},reason=z.get("reason",end["states"]["admit"]))
        else:
            result=dict(**audit.source_report(root.parent,j["batch"],j["fp"],block=2),
                        ran=True,choice=receipt(base,"admit")["chosen"])
    else:
        states={k:read(root/f"state/{k}.json")["state"] for k in j["after"]}
        records={k:receipt(root,k) for k,v in states.items() if v=="done"}
        choices={r["choice"] for r in records.values() if r["ran"]}
        check(len(choices)<2,"selection drift")
        methods={k:v for r in records.values() for k,v in r["methods"].items()}
        summary=audit.totals(methods,stage.BASE,stage.FIXED,stage.SIMPLE,stage.CONTRASTS)
        result=dict(eligible=all(v=="done" for v in states.values()) and summary["complete_baselines"],
                    methods=methods,states=states,summary=summary,chosen=next(iter(choices),None),
                    skipped={k:v["reason"] for k,v in records.items() if not v["ran"]},
                    formal_speedup=None,scope="Conditional simulation development. No holdout certification.")
    write(folder/"comparison.json",result)
    return result
