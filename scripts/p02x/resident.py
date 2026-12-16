"""P02 D57 resident queue. Only a frozen source can define new commands."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT/"work/p02x"
PLAN = ROOT/"experiments/terrain_memory/p02x"
POOL = Path("/root/autodl-tmp/MCP-RL-w61-joint/work/w61/pool")
OLD = POOL.parents[3]/"MCP-RL-p01-runtime"
PY = [sys.executable, "-B", "-u", "-m", "p02x.resident"]
CPU = [0,2,2,5,5,4,2,2,1]
GPU = [0,40,4,0,0,0,40,0,0]
FLAGS = dict(deadline=None,wall_deadline_enabled=False,kill_on_conversation_end=False)


def read(f):
    return json.loads(f.read_text())


def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,allow_nan=False).encode()).hexdigest()


def put(f, x):
    tmp = f.with_name(f.name+f".{os.getpid()}.tmp")
    with tmp.open("w") as s:
        json.dump(x,s,allow_nan=False,sort_keys=True)
        s.flush()
        os.fsync(s.fileno())
    tmp.replace(f)


def graph():
    series=os.getenv('P02_SERIES')
    if series=='controls':
        from .turns import tasks as controls
        return controls()
    if series in ('bed','placement','recount','evaluation','contact','vector','bounded','crossing','search','early','clock','slab','balance','phase5','domain5','support5','contact5','coupling5','path5','focus6','tail6','strain7','stride7','return7','chart7','footlog7','native7','seal7'):
        return read(PLAN/(series+'-repair.json'))['tasks']
    tasks = {}
    def add(key,lane,mod,*args,after=(),gate=(),priority=0,kind="science",gpu=False,cores=1):
        if mod=="develop" or key in tasks or not 1<=cores<=CPU[lane]:
            raise ValueError(key)
        tasks[key] = dict(mod=mod,args=list(map(str,args)),after=list(after),gate=list(gate),
                          priority=priority,kind=kind,lane=lane,cores=cores,gpu=GPU[lane] if gpu else 0)
    add("L7_last_hold",7,"audit")
    add("L5_cases",5,"design")
    add("L2_cycle",2,"tmp")
    add("L2_fit_check",2,"material_fit",after=["L2_cycle"])
    add("L3_extraction",3,"extract",OLD/"work/w63/jobs",DATA/"rr5k.npz",kind="forecast")
    add("L4_margin",4,"margin",OLD/"work/w63/jobs",kind="forecast")
    add("L8_inventory",8,"storage","inventory")
    add("L8_upload",8,"storage","upload","--runtime",OLD,after=["L8_inventory"],kind="publish")
    add("L8_plan",8,"storage","plan","--runtime",OLD,"--consumers",DATA/"consumers.json",
        after=["L8_upload"],kind="retire")
    add("L8_apply",8,"storage","apply","--runtime",OLD,"--consumers",DATA/"consumers.json",
        after=["L8_plan"],kind="retire")
    add("L8_signals_plan",8,"storage","plan","--runtime",OLD,"--consumers",DATA/"consumers.json",
        after=["L8_apply","L3_extraction","L3_paths"],kind="retire")
    add("L8_signals_apply",8,"storage","apply","--runtime",OLD,"--consumers",DATA/"consumers.json",
        after=["L8_signals_plan"],kind="retire")
    grid = []
    for dx in (4,2,1):
        for width in (6,10,16):
            key = f"L1_dx{dx}_w{width}"
            add(key,1,"mpm","--device","cuda:0","--dx-mm",dx,"--width-d",width,
                "--diameter-mm",44,"--phi-deg",30,gpu=True,cores=2)
            grid.append(key)
    add("L1_M1",1,"m1",*(DATA/(k+".json") for k in grid),after=grid)
    # The initial CPU data show strong dependence on depth and particles per cell.
    # Backfill below is a separate diagnostic, never a replacement for an M1 item.
    for dx in (4,2):
        parent=f"L1_dx{dx}_w6"
        for depth,ppc,phi in ((1,1,30),(3,1,30),(4,1,30),(2,2,30),(2,1,20),(2,1,40)):
            add(f"L1_sensitivity_dx{dx}_depth{depth}_ppc{ppc**3}_phi{phi}",1,"mpm",
                "--device","cuda:0","--dx-mm",dx,"--width-d",6,"--diameter-mm",44,
                "--phi-deg",phi,"--ppc-axis",ppc,"--depth-d",depth,
                after=[parent],gpu=True,cores=2,priority=1)
    for lead in (4,1,2,8,16):
        add(f"L3_predict_{lead}",3,"forecast",OLD/"work/w63/jobs","--lead",lead,
            priority=int(lead!=4),kind="forecast")
    # D57 is compute-only. Reviewed changes arrive from the SSH operator.
    # Activate pre-registered blocks in dependency order. No shell text from receipts.
    ext = PLAN/"extensions.json"
    if ext.is_file():
        for r in read(ext):
            add(r["id"],r["lane"],r["module"],*r["args"],after=r["after"],gate=r["gate"],
                priority=r.get("priority",0),gpu=r.get("gpu",False),cores=r.get("cores",1))
    # Optional block chains are material-specific. Only a previous positive stop-rule
    # decision enables its successor. A frozen adapter is required to produce that decision.
    chains=PLAN/"chains.json"
    if chains.is_file():
        for chain in read(chains):
            after=chain["prerequisites"]
            if not after or not 1<=chain["blocks"]<=8:
                raise ValueError("block definition")
            for block in range(chain["blocks"]):
                key=chain["id"]+f"_b{block}"
                add(key,chain["lane"],chain["module"],*chain["args"],"--block",block,
                    after=after,gate=after,cores=chain["cores"],gpu=chain["gpu"])
                after=[key]
    if 'L3_paths' not in tasks:
        tasks['L8_signals_plan']['after'].remove('L3_paths')
    for k,t in tasks.items():
        if t['mod']=='ladder' and t['args'][-1] in ('E300','E600'):
            # Original E60 uses a CUDA W44 actor. Account the frozen inference
            # against the 4 GiB auxiliary allocation; exclude simultaneous L2 use.
            t.update(gpu=4,borrow=2,scratch=18,ram=12)
        if t['mod']=='field':
            t.update(scratch=24,ram=18)
        if t['mod']=='gates' and t['args'][0]=='B3':
            t.update(scratch=22,ram=10)
        if t['mod']=='instruments':t.update(scratch=12)
        if t['mod']=='mpm' and '--depth-d' in t['args']:
            t['priority']=-1
    import graphlib, re
    for k,t in tasks.items():
        if not re.fullmatch("[A-Za-z0-9_-]+", k) or not re.fullmatch("[a-z0-9_]+",t["mod"]):
            raise ValueError("invalid task")
        if not set(t["gate"])<=set(t["after"])<=tasks.keys():
            raise ValueError(k)
    list(graphlib.TopologicalSorter({k:t["after"] for k,t in tasks.items()}).static_order())
    if os.getenv("P02_SERIES")=="follow":
        from .follow import selected
        return selected(tasks)
    return tasks


def eligible(t, status, free):
    if t["gpu"] and free < 8192+t["gpu"]*1024:
        return False
    if any(status.get(k,{}).get("state")!="done" for k in t["after"]):
        return False
    if any(status[k].get("passed") is not True for k in t["gate"]):
        return False
    return True


def result_path(key, attempt):
    return DATA/f"{key}.{attempt}.exit"


def worker(key, attempt):
    # Orphan-safe terminal receipt survives coordinator restart.
    frozen = read(DATA/"graph.json")
    t = frozen["tasks"][key]
    mod = t["mod"]
    if (frozen["sha"] != head() or graph() != frozen["tasks"] or
        sp.check_output(["git","status","--porcelain","--untracked-files=no"],cwd=ROOT)):

        raise ValueError("changed graph")
    name = f'p02x-{frozen["hash"][:12]}-{key}-{attempt}'
    spare = read(POOL/"capacity.json")["spare_gpu_mib"]
    mib = t["gpu"]*1024+max(8192-spare,0) if t["gpu"] else 0
    lease = [sys.executable,"-B",str(ROOT/"scripts/w61/lease.py"),"--runtime",str(ROOT),
        "--job",name,"--slots",str(2 if t["cores"]>3 else 1),"--cores",str(t["cores"]),
        "--ram-gib",str(t.get("ram",12 if t["gpu"] else 4)),"--gpu-mib",str(mib),
        "--scratch-gib",str(t.get("scratch",2)),"--"]
    cmd = [sys.executable,"-B","-u","-m","p02x."+mod,*t["args"]]
    path = DATA/f"{key}.{attempt}.log"
    started=time.time()
    before=os.statvfs(ROOT)
    with path.open("xb") as log:
        rc = sp.call(lease+cmd, stdout=log, stderr=sp.STDOUT, cwd=ROOT)
    try:
        # Native C solvers can flush text after Python prints its result.
        from collections import deque
        with path.open("rb") as f:
            tail=deque((ln for ln in f if ln.startswith(b"{") and ln.rstrip().endswith(b"}")),maxlen=1)
        x=json.loads(tail[-1])
        ok = rc==0 and isinstance(x,dict) and x.get("ok",mod=="storage") is True
    except (ValueError, IndexError, AttributeError):
        x,ok = {},False
    after=os.statvfs(ROOT)
    row = dict(rc=rc,success=ok,attempt=attempt,job=name,finished_unix=time.time(),
               elapsed_s=time.time()-started,df_before=before.f_bavail*before.f_frsize,df_after=after.f_bavail*after.f_frsize)
    ticket=POOL/"jobs"/(name+".json")
    if ticket.exists():
        proof=read(ticket)
        ok=ok and proof["state"]=="ended" and proof["exit_code"]==rc and proof["runtime"]==str(ROOT) and proof["command"]==cmd
        row.update(success=ok,lease_sha256=hashlib.sha256(ticket.read_bytes()).hexdigest(),slots=proof.get("slots",[]))
    if ok and mod=="storage": x["ok"]=True
    if ok:
        put(DATA/(key+".json"),x)
        row.update(sha256=hashlib.sha256((DATA/(key+".json")).read_bytes()).hexdigest(),
                   passed=x.get("passed"))
    put(result_path(key, attempt),row)


def head():
    return sp.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()


def decision(kind, attempt, success):
    if success:
        return "done"
    if kind=="publish" and attempt<6:
        return "retry"
    return "issue"


def live(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")",1)[1].split()[0]!="Z"
    except FileNotFoundError:
        return False


def recover(tasks, states, now):
    for k,row in states.items():
        if row["state"] not in ("running","submitted","waiting"):
            continue
        end = result_path(k,row["attempt"])
        if end.is_file():
            try:
                fin=read(end)
                if type(fin.get("success"))!=bool or (fin["success"] and "sha256" not in fin):
                    raise ValueError("invalid receipt")
            except (ValueError,AttributeError):
                row.update(state="issue",reason="corrupt terminal receipt")
                continue
            if fin["success"]:
                f = DATA/(k+".json")
                if not f.is_file() or hashlib.sha256(f.read_bytes()).hexdigest()!=fin["sha256"]:
                    row["state"]="issue"
                    continue
            row.update(fin,state=decision(tasks[k]["kind"],row["attempt"],fin["success"]))
            if row["state"]=="retry":
                row["after_s"]=now+15*2**(row["attempt"]-1)
        elif not row.get("pid") or not live(row["pid"]):
            # Uncertain whether the lease got as far as a physical run. Never repeat it.
            row.update(state="issue",reason="no terminal receipt, reconcile W61 manually")


def free_mib():
    try:
        return int(sp.check_output(["nvidia-smi","-i","0","--query-gpu=memory.free",
            "--format=csv,noheader,nounits"],text=True).strip())
    except (ValueError, OSError, sp.CalledProcessError):
        return 0


LIVE={"submitted","waiting","running"}

def jobname(doc,k,attempt):
    return f'p02x-{doc["hash"][:12]}-{k}-{attempt}'

def observe(doc,rows):
    for k,r in rows.items():
        if r['state'] not in LIVE:continue
        name=jobname(doc,k,r['attempt'])
        p=POOL/'jobs'/(name+'.json')
        if not p.is_file():continue
        lease=read(p)
        if lease['runtime']!=str(ROOT) or lease['job']!=name:
            r.update(state='issue',reason='lease identity')
            continue
        r.update(job=name,lease_state=lease['state'])
        if lease['state'] in ('waiting','running'):r['state']=lease['state']
        if lease.get('started'):r.update(started=lease['started'],child=lease['pid'],slots=lease['slots'])
        if lease['state']=='ended':r['state']='submitted'

def measure(doc,rows):
    from w61.lease import resources,current_capacity
    sample=resources()
    sample.update(unix=time.time(),capacity=current_capacity(),running={},waiting=[])
    for k,r in rows.items():
        if r['state'] not in LIVE:continue
        if r['state']!='running':
            sample['waiting'].append(k)
            continue
        sample['running'][k]=dict(child=r['child'],slots=r['slots'])
    sample['write_bytes']=sum(int(s.split('=')[1]) for ln in Path('/sys/fs/cgroup/io.stat').read_text().splitlines()
                          for s in ln.split() if s.startswith('wbytes='))
    with (DATA/'usage.jsonl').open('a') as f:f.write(json.dumps(sample)+'\n')
    put(DATA/'last_usage.json',sample)

def serve():
    if not os.environ.get("TMUX") or ROOT.parent!=POOL.parents[3] or not ROOT.name.startswith("MCP-RL-p02x-"):
        raise ValueError("isolated D57 tmux worktree required")
    if Path(os.environ.get("W61_POOL",POOL)).resolve()!=POOL or not (POOL/"capacity.json").is_file():
        raise ValueError("missing shared W61 pool")
    if sp.check_output(["git","status","--porcelain","--untracked-files=no"],cwd=ROOT):
        raise ValueError("dirty source")
    DATA.mkdir(exist_ok=True,parents=True)
    lock=(DATA/"lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    tasks = graph()
    doc = dict(sha=head(),tasks=tasks,**FLAGS)
    doc["hash"] = digest(doc)
    manifest=DATA/"graph.json"
    if manifest.exists() and read(manifest)!=doc:
        raise ValueError("use another worktree for changed source")
    put(manifest,doc)
    if not (DATA/"consumers.json").is_file() or read(DATA/"consumers.json")!=read(PLAN/"consumers.json"):
        raise ValueError("deploy the reviewed P01 consumer registry")
    f=DATA/"state.json"
    state=read(f) if f.is_file() else dict(tasks={},hash=doc["hash"],**FLAGS)
    if state["hash"]!=doc["hash"]:
        raise ValueError("foreign queue")
    rows=state["tasks"]
    children={}
    writer=None
    sample_at=0
    while True:
        now=time.time()
        children={k:v for k,v in children.items() if v.poll() is None}
        recover(tasks,rows,now)
        observe(doc,rows)
        if now>=sample_at:
            measure(doc,rows)
            sample_at=now+30
        if (DATA/'PUBLISH').exists() and (writer is None or writer.poll() is not None):
            from .publish import ready,milestones
            if ready({**rows,**milestones()},now):
                writer=sp.Popen([sys.executable,"-B","-u","-m","p02x.publish"],cwd=ROOT,
                    start_new_session=True,stdin=sp.DEVNULL)
        for k,row in rows.items():
            if row["state"]=="done":
                output=DATA/(k+".json")
                if not output.is_file() or hashlib.sha256(output.read_bytes()).hexdigest()!=row["sha256"]:
                    row.update(state="issue",reason="missing or changed receipt")
        if head()!=doc["sha"]:
            raise ValueError("runtime head changed")
        put(f,state)
        busy={tasks[k]["lane"] for k,r in rows.items() if r["state"] in LIVE}
        busy.update(tasks[k]["borrow"] for k,r in rows.items() if r["state"] in LIVE and "borrow" in tasks[k])
        # Two independent one-core controller cases can occupy L7. One CUDA
        # inference reservation at most, always charged against the auxiliary lane.
        control_load=sum(tasks[j]['cores'] for j,r in rows.items() if r['state'] in LIVE and tasks[j]['lane']==7)
        review=[]
        prior=None
        if os.getenv("P02_SERIES")=="follow":
            from .follow import provenance,available
            prior=provenance()
        if os.getenv('P02_SERIES')=='controls':
            from .turns import prior as control_states,available
            prior=control_states(rows)
        for k,t in sorted(tasks.items(),key=lambda x:x[1]["priority"]):
            prev=rows.get(k,{})
            if prev.get("state")=="done" and prev.get("passed") is False:
                review.append(k+" negative gate, no promotion")
            if prev.get("state")=="issue":
                review.append(k+" inspect original log and W61 record")
                continue
            if prev.get("state") not in (None,"retry") or prev.get("after_s",0)>now:
                continue
            if os.getenv('P02_SERIES')=='search' and t['lane']==7:
                from .search_window import capacity
                if not capacity():
                    review.append(k+' queued behind active L7 owners')
                    continue
            if prior is not None and not available(k,t,prior):
                continue
            if t['mod']=='tail6' and t['args'][0]=='capture':
                from .tail6 import child_ready
                if not child_ready():
                    review.append(k+' awaiting original 004 receipt')
                    continue
            if t['mod'] in ('focus','tail6') and t['args'][0]=='join':
                from .focus import STABLE,WIDE
                if read(STABLE/'state.json')['tasks'].get(WIDE,{}).get('state')!='done':
                    review.append(k+' awaiting the original wide graph')
                    continue
            if t['mod']=='revisit_measure' and t['args'][0]=='one':
                from .revisit_measure import V1,STABLE
                prev_data=V1 if t['args'][1]=='noise_loaded' else STABLE
                if read(prev_data/'state.json')['tasks'].get('L5_'+t['args'][1],{}).get('state')!='done':
                    review.append(k+' waiting for original measurements')
                    continue
            if t["kind"]=="retire" and not (DATA/"consumers.json").exists():
                review.append(k+" waiting for audited consumers")
                continue
            if t["kind"]=="forecast" and not (OLD/"work/w63/jobs").is_dir():
                review.append(k+" missing P01 input")
                continue
            if os.getenv('P02_SERIES')=='seal7':
                spec=read(PLAN/'seal7-repair.json')
                if t['mod']=='return_score':
                    owner=spec['owner']
                    keys=['L5U_'+'_'.join(t['args'])]
                else:
                    owner=spec['placement_predecessor']
                    keys=['L4X_TM02_loaded','L4X_TM02_fresh']
                owner_root=ROOT.parent/('MCP-RL-p02x-'+owner['source'][:12])/'work/p02x'
                owner_state=read(owner_root/'state.json')
                if owner_state['hash']!=owner['graph']:raise ValueError('different graph owner')
                if any(owner_state['tasks'].get(key,{}).get('state')!='done' for key in keys):continue
            if t['mod']=='return_evidence' and t['args']==['strides']:
                bindings=read(PLAN/'footlog7-repair.json')['sources']
                if any(read(ROOT.parent/('MCP-RL-p02x-'+bindings[name]['source'][:12])/'work/p02x/state.json')['tasks'].get(
                    prefix+'_TM02_'+hist,{}).get('state')!='done' for name,prefix in [('stride7','L4Q'),('chart7','L4X')]
                    for hist in ('fresh','loaded')):
                    continue
            if os.getenv('P02_SERIES')=='chart7' and t['lane'] in (1,4):
                name='strain7' if t['lane']==1 else 'stride7'
                src=read(PLAN/'chart7-repair.json')['priors'][name]['source']
                parent=ROOT.parent/('MCP-RL-p02x-'+src[:12])/'work/p02x'
                prior_tasks=read(parent/'graph.json')['tasks']
                prior_rows=read(parent/'state.json')['tasks']
                if any(prior_rows.get(key,{}).get('state') not in ('done','issue')
                       for key,task in prior_tasks.items() if task['lane']==t['lane']):
                    continue
            if t["lane"]==7:
                if control_load+t["cores"]>(1 if prior is not None else CPU[7]):continue
            elif os.getenv("P02_SERIES") in ("slab","domain5","contact5","coupling5") and t['mod']=='mpm':
                group=read(PLAN/(os.environ['P02_SERIES']+'-repair.json'))
                if sum(tasks[j]['cores'] for j,r in rows.items() if r['state'] in LIVE)>=group['parallel']:continue
            elif t["lane"] in busy:continue
            if t.get("borrow") in busy or (DATA/("HOLD_"+k)).exists():
                continue
            if k.startswith('L7_') and k.endswith('_E60') and t['gate']:
                # Candidate release needs a separate remote regression commit.
                from .publish import ACK,key_for
                reg=t['gate'][0]
                if rows.get(reg,{}).get('passed') is True and not (ACK/(key_for(reg,rows[reg])+'.json')).is_file():
                    review.append(k+' waiting for the verified regression commit')
                    continue
            if t["mod"]=="field" and t["args"][0]=="noiseWide":
                width=DATA/'L5_width.json'
                if not width.exists() or read(width)['widened_control_m'] is None:
                    continue
            if not eligible(t,rows,free_mib() if t["gpu"] else 0):
                failures=[n for n in t["after"] if rows.get(n,{}).get("state")=="issue" or
                    (n in t['gate'] and rows.get(n,{}).get("state")=="done" and rows[n].get("passed") is not True)]
                if failures: review.append(k+" blocked by "+", ".join(failures))
                continue
            attempt=prev.get("attempt",0)+1
            name=jobname(doc,k,attempt)
            if (POOL/'jobs'/(name+'.json')).exists() or (DATA/f"{k}.{attempt}.log").exists():
                rows[k]=dict(state="issue",reason="previous submission without state",attempt=attempt)
                continue
            rows[k]=dict(state="submitted",attempt=attempt,registered_unix=now,job=name)
            put(f,state)
            child=sp.Popen(PY+["worker",k,str(attempt)],cwd=ROOT,start_new_session=True,stdin=sp.DEVNULL)
            children[k]=child
            rows[k]["pid"]=child.pid
            busy.add(t["lane"])
            if t["lane"]==7:control_load+=t["cores"]
            if "borrow" in t:busy.add(t["borrow"])
            put(f,state)
            print("dispatched",k,child.pid,flush=True)
        for p in (DATA/'publication').glob('*.error'):
            if not p.with_suffix('.json').exists():
                problem=read(p); review.append(problem['task']+' publication attempt '+str(problem['attempt'])+' '+problem['error'])
        target=DATA.parent/"p/REVIEW.md"
        target.parent.mkdir(parents=True,exist_ok=True)
        body="# P02 live issues\n\n"+"".join("- "+x+"\n" for x in review)
        if not target.exists() or target.read_text()!=body:
            target.write_text(body)
        time.sleep(4)


if __name__=="__main__":
    if sys.argv[1:]==["serve"]:
        serve()
    elif sys.argv[1:]==["check"]:
        print(json.dumps(dict(tasks=graph(), **FLAGS),indent=2))
    elif sys.argv[1]=="worker":
        worker(sys.argv[2],int(sys.argv[3]))
    else:
        raise SystemExit("check | serve")
