"""Single rank in one W61 lease. All ranks share the lease owner's CPU mask.
At the first completed update they rendezvous for a common steady clock.
"""
from contextlib import ExitStack
from unittest.mock import patch
import hashlib,json,math,os,sys,time
from p07.common import W,put,read,sha,check,now
from p08.v3_plan import case,specs,job,SHORT,LONG
from p08.v3_scope import target

def digest(value):
    """Serialize typed tensors, never torch ZIP names, paths or wall clocks."""
    import torch
    h=hashlib.sha256()
    def field(b):
        h.update(len(b).to_bytes(8,'big'));h.update(b)
    def visit(v):
        if isinstance(v,torch.Tensor):
            a=v.detach().cpu().contiguous()
            check(not a.is_floating_point() or bool(torch.isfinite(a).all()),'nonfinite checkpoint')
            field(('tensor:'+str(a.dtype)+str(list(a.shape))).encode());field(a.numpy().tobytes())
        elif isinstance(v,dict):
            field(('map:'+str(len(v))).encode())
            for key in sorted(v,key=str):
                visit(key);visit(v[key])
        elif isinstance(v,(tuple,list)):
            field((type(v).__name__+str(len(v))).encode())
            for x in v:visit(x)
        else:
            field(json.dumps(v,allow_nan=False,sort_keys=True).encode())
    visit(value)
    return h.hexdigest()

def certify(folder,r,arm,seed,count,rev):
    import torch
    check(r['source']==rev and r['actual_arm']==arm and r['seed']==seed and
          r['update']==count and r['training_complete'] and r['optimizer_steps']==32*count
          and r['policy_decisions']==16384*count and r['physics_steps']==1638400*count
          and r['feedback_steps']==163840*count,'training result')
    check(sha(folder/r['checkpoint']['name'])==r['checkpoint']['sha256'],'last checkpoint')
    states={}
    for t in sorted({1,count,*range(64,count+1,64)}):
        f=folder/f'update-{t:06d}.pt'
        d=torch.load(f,map_location='cpu',weights_only=True)
        check(d['update']==t and d['seed']==seed and d['protocol']['P08_treatment']==arm and
              d['source_files']['source']==rev and d['initial_sha256']==r['initial_sha256'] and
              d['schedule_sha256']==r['schedule_sha256'] and len(d['optimizer']['state'])==17 and
              all(int(v['step'])==t*32 for v in d['optimizer']['state'].values()),'checkpoint identity')
        states[str(t)]={k:digest(d[k])for k in ('actor','critic','aux','logstd','optimizer','rng',
                           'cuda_rng','episode_serial','previous_gyro')}
    hist=[json.loads(line) for line in (folder/'progress.jsonl').read_text().splitlines()]
    check(len(hist)==count,'missing rounds')
    for i,e in enumerate(hist,1):
        check(e['update']==i and e['physics_steps']==1638400*i and e['policy_decisions']==16384*i
              and e['optimizer_steps']==32*i and e['feedback_steps']==163840*i and
              all(math.isfinite(e[x])for x in ('mean_reward','speed_mae','grad_norm','actor_loss','critic_loss')),
              'training clock or loss')
    logs=[{k:v for k,v in r0.items() if k not in ('id','at','elapsed_s','last_update_s','decisions_s',
           'checkpoint','torch_peak_mib','reserved','source')}for r0 in hist]
    signature=dict(initial=r['initial_sha256'],schedule=r['schedule_sha256'],states=states,log=digest(logs))
    return dict(arm=arm,seed=seed,directory=folder.name,hash=digest(signature),state=signature,
        final_sha=r['checkpoint']['sha256'],actor_hash=r['actor_hash'],totals=r['totals'],
        first_warning=r['first_warning'],updates=count,actions=r['policy_decisions'],
        physics=r['physics_steps'],steps=r['optimizer_steps'],last_reward=r['mean_reward'],last_mae=r['speed_mae'])

def execute(root,stage,wave,rank,rev,owner):
    # gpu installs the matching MJWarp/MuJoCo 4 binding before other imports.
    from p02x import gpu
    import torch
    from p07 import gait
    from p08 import fast_vector,train,v3_validate,v3_many
    torch.set_num_threads(1)
    label,p,n,physical=case(stage)
    group=specs(stage)[wave][rank]
    count=SHORT['updates'] if stage.startswith('rate-') else LONG['updates']
    check(len(group)==n and 0<=rank<p,'rank')
    d=root/f'worker-{rank}';d.mkdir()
    paths=[d/f'lane-{i}-{a}-{s}'for i,(a,s) in enumerate(group)]
    for f in paths:f.mkdir()
    check(gpu.mw.__version__==gpu.mj.__version__=='4.0.0' and gpu.wp.__version__=='1.20.0'
          and torch.cuda.device_count()==1,'physical stack')
    old_save=gait.save
    check(old_save is fast_vector.save,'clock hook')
    ready=set();finished=set();clock={}
    def save(path,row):
        old_save(path,row)
        if path.name!='live.json':return
        i=row['update']
        if i not in (1,count):return
        seen=ready if i==1 else finished
        check(path.parent in paths and path.parent not in seen,'duplicate crossing')
        seen.add(path.parent)
        if len(seen)!=n:return
        torch.cuda.synchronize()
        if i==count:
            clock['last']=time.monotonic()
            return
        clock['ready']=time.monotonic()
        put(d/'ready.json',dict(at=now(),pid=os.getpid(),rank=rank,time=clock['ready']))
        while not (root/'go.json').exists():
            check(os.getppid()==owner and not (root/'cancel.json').exists(),'rank failed before rendezvous')
            time.sleep(.02)
        clock['release']=read(root/'go.json')['time']
    torch.cuda.reset_peak_memory_stats()
    clock['start']=time.monotonic()
    with ExitStack() as stack:
        stack.enter_context(patch.object(gait,'save',save))
        stack.enter_context(patch.object(fast_vector,'save',save))
        stack.enter_context(v3_validate.mode(physical))
        if n==1:
            a,s=group[0]
            rows=[train.train(paths[0],rev,'train'if count==512 else 'probe',a,s)]
        else:
            rows=v3_many.train_many(paths,rev,group,updates=count,graph=False)
    torch.cuda.synchronize()
    clock['training_end']=time.monotonic()
    check(len(ready)==len(finished)==len(rows)==n and clock['last']>clock['release']>=clock['ready'],
          'timing coverage')
    if n>1:
        graph=read(paths[0]/'v3.json')
        check(graph['optimizer_steps']==n*count*32 and graph['capture_count']==n and
              graph['replays']==n*(32*count-4) and len(graph['rollout_blocks'])==2*n and
              all(r['calls']==count*32 and r['replays']==32*count-4 for r in graph['rollout_blocks']),
              'partial CUDA graph')
    records=[certify(path,r,arm,seed,count,rev) for path,r,(arm,seed) in zip(paths,rows,group)]
    result=dict(pid=os.getpid(),owner=owner,rank=rank,source=rev,stage=stage,wave=wave,clock=clock,
        device=torch.cuda.get_device_name(),torch=str(torch.__version__),slots=os.environ['W61_SLOTS'],
        reserved_mib=torch.cuda.max_memory_reserved()/2**20,records=records)
    put(d/'rank.json',result)
    print(now(),stage,wave,rank,'complete',flush=True)

def main(stage,wave,rank):
    owner=os.getppid()
    with target(stage=stage,child=True) as rev:
        check(os.getenv('V3_LEADER')==str(owner),'wrong parent')
        root=W/job(stage)/f'wave-{wave:02d}'
        check(root.is_dir() and root.resolve()==root and not (root/'cancel.json').exists(),'wave path')
        execute(root,stage,wave,rank,rev,owner)

if __name__=='__main__':
    main(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
