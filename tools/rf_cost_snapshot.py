"""Small Go2 pilot summary from process receipts, masks and optimizer audit."""
from collections import Counter
import json
import os
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"scripts"),str(ROOT/"tools")]
from tools.rf_world_state import check,digest,load,save
from robofidelity import cost_plan as plan


def derive(root):
    proof=load(root/"results/pilot-audit.json")
    summary={}
    for name,spec in plan.pilot().items():
        path=root/"records"/(name+".json")
        data=load(path)
        folder=root/"run"/name
        check(spec==data["spec"] and data["masks"]==digest(folder/"masks.bin")
              and digest(folder/"complete.json")==data["proof"],"receipt")
        cpu=load(root/"logs"/(name+".json"))
        check(cpu["record"]==digest(path) and cpu["process_s"]==proof["times"][name],"process timer")
        masks=(folder/"masks.bin").read_bytes()
        blocks=[json.loads(s) for s in (folder/"blocks.jsonl").read_bytes().splitlines()]
        quotas=[q for b in blocks for q in b["quota"]]
        check(len(quotas)==64 and len(masks)==64*8*64,"updates")
        for i,row in enumerate(quotas):
            for lane,n in enumerate(row):
                off=(8*i+lane)*64
                check(n==sum(bin(x).count("1") for x in masks[off:off+64]),"mask")
        for start in range(0,64,4):
            check(all(sum(col)==512 for col in zip(*quotas[start:start+4],strict=True)),"window")
        histogram=Counter(x for row in quotas for x in row)
        graph=data["solver"].get("by_width",{})
        summary[name]=dict(record=digest(path),mask=data["masks"],steps=data["steps_all"],
            process_s=cpu["process_s"],loop_s=data["loop_s"],histogram=dict(histogram),
            routes=blocks[-1]["route_counts"],graph_widths=graph,
            price_changes=sum(r["changed_from_gain"] for r in blocks),
            max_forecast_loss=max(r["max_predicted_loss"] for r in blocks),
            warnings=data["warnings"],falls=data["falls"])
    return dict(source=digest(__file__),audit=digest(root/"results/pilot-audit.json"),rows=summary,
                scope="Two PPO updates per process on a co-resident GPU. No E12 or speed inference.")


if __name__=="__main__":
    check(os.getenv("CODEX_HOOK")=="0" and os.getenv("CUDA_VISIBLE_DEVICES")=="-1","CPU")
    root=Path(sys.argv[1])
    save(root/"results/pilots.json",derive(root))
