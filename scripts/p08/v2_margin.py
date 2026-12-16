"""Independent ABBA follow-up on peak. No acceptance decisions or pooling with the first run."""
import gc,os,hashlib
from pathlib import Path
import numpy as np
from p08.v2_closed import SHA,rollout,compact,diff,need
from p07.common import put

def run(folder,out):
    import torch
    from p04.e12_eval import schedule,NOW_HASH
    from p02x.rigid_train import qualification
    need(os.getenv('W61_SLOTS')=='local-dev-5080' and qualification()['passed'],'local diagnostic')
    torch.set_num_threads(1)
    states=[]
    for k,h in SHA.items():
        p=Path(folder)/(k+'.pt')
        need(hashlib.sha256(p.read_bytes()).hexdigest()==h,'hash')
        states.append(torch.load(p,map_location='cpu',weights_only=True)['actor'])
    plan=schedule('now')
    traces={};timings=[]
    for label in ('a1','b1','b2','a2'):
        rows,t=rollout(plan,states if label.startswith('b') else states[1:])
        traces[label]=rows[-1]
        print(label,int(rows[-1]['strict'].sum()),flush=True)
        timings.append(t)
        gc.collect()
    need(len(set(t['first_actions'][-1]for t in timings))==1,'first action')
    pairs={x+'_'+y:diff(traces[x],traces[y])for x,y in (
        ('a1','a2'),('b1','b2'),('a1','b1'),('a1','b2'),('a2','b1'),('a2','b2'))}
    varies=np.ptp(np.stack([r['strict'] for r in traces.values()]).astype(int),axis=0)
    cases={}
    for i in np.flatnonzero(varies):
        cases[str(i+64)]={k:dict(strict=bool(m['strict'][i]),stop_margin_mm_s=50.-1000.*float(m['stop_peak_mps'][i]),
                   restart_margin_mm_s=1000.*float(m['restart_margin_mps'][i]))for k,m in traces.items()}
    report=dict(weights=SHA,matrix=NOW_HASH,arm='peak',order=list(traces),timings=timings,
                changes=cases,pairs=pairs,observations={k:compact(v)for k,v in traces.items()})
    put(Path(out),report)
    return cases
