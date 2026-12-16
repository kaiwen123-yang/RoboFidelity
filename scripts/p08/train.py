"""P08 uses the pinned S7 optimizer, plant and E12 scorer in an isolated process."""
import sys,os,time,traceback,hashlib,json
from p07.common import W,ROOT,check,revision,read,put,sha,POOL,now
from p08.training_plan import FRESH,BRIDGE
from pathlib import Path

def train(path,rev,mode,arm,seed):
    import torch
    from p07 import gait as g
    from p07.objectives import Rewards
    probe=mode=='probe'
    count=8 if probe else 512
    check((probe and arm=='coupled' and 8111<=seed<=8134) or
         (not probe and ((arm in FRESH and 8011<=seed<=8016) or (arm in BRIDGE and 7914<=seed<=7916))),'cohort')
    class Contrast(Rewards):
        def compute(self,stopped,xy,swap,terminal):
            bonus,lock=super().compute(stopped,xy,swap,terminal)
            if arm=='peak':
                # Only change the pooling operator in the continuous part.
                # The 101-point lock, event term and policy inputs remain unchanged.
                sq=(xy*xy).sum(-1)
                diff=torch.exp(-160*sq.amax(0))-torch.exp(-160*sq.mean(0))
                bonus=bonus+(.35*diff)*stopped*(~terminal)
            if arm=='swap':bonus=bonus*(~stopped)
            return bonus,lock
    base='coupled' if arm in ('peak','swap') else arm
    g.SEEDS=tuple(sorted(set(g.SEEDS+(seed,))))
    g.UPDATES=count
    g.SPEC=dict(g.SPEC,updates=count)
    g.Rewards=Contrast
    g.PROTOCOL=dict(g.PROTOCOL,P08_treatment=arm,P08_mode=mode,updates=count,wrapper=sha(Path(__file__)))
    put(path/'assignment.json',dict(mode=mode,treatment=arm,seed=seed,base=base,updates=count,protocol=g.PROTOCOL))
    result=g.train(path,rev,base,seed)
    check(result['optimizer_steps']==32*count and result['physics_steps']==1638400*count,'optimizer budget')
    state=torch.load(path/result['checkpoint']['name'],weights_only=True,map_location='cpu')
    check(state['protocol']==g.PROTOCOL and state['seed']==seed and state['update']==count,'treatment readback')
    # Equality of initial parameters, scenario schedule and step counts only.
    # The final parameter hash and raw learning curves test numerical variation separately.
    h=hashlib.sha256()
    for k,v in sorted(state['actor'].items()):
        h.update(k.encode());h.update(v.contiguous().numpy().tobytes())
    signature=hashlib.sha256(json.dumps([result[k] for k in
              ('initial_sha256','schedule_sha256','optimizer_steps','physics_steps')]).encode()).hexdigest()
    return dict(result,actual_arm=arm,mode=mode,signature=signature,actor_hash=h.hexdigest(),physical=0,positions=0,
                status='probe' if probe else 'trained',wrapper=sha(Path(__file__)))

def score(path,rev,mode,arm,seed):
    from p07.panel import locked_score,ref,provenance,train as g
    key=f'P04-dev-P8-fit-{arm}-{seed}'
    src=W/key;lease=read(POOL/(key+'.json'))
    check(lease['state']=='ended' and lease['exit_code']==0 and lease['runtime']==str(ROOT),'training lease')
    r=read(src/'result.json');a=read(src/'start.json')
    file=src/'update-000512.pt'
    check(r['source']==rev and r['actual_arm']==arm and r['seed']==seed and r['mode']=='train'
        and r['wrapper']==sha(Path(__file__)) and r['update']==512 and r['optimizer_steps']==16384
        and r['checkpoint']['sha256']==sha(file) and not r['blocked'],'checkpoint')
    check(a['source_files']==provenance(),'source drift')
    g.SEEDS=tuple(sorted(set(g.SEEDS+(seed,))))
    meta=dict(id=path.name,checkpoint_arm='keep_avg',seed=seed,checkpoint=sha(file),initial_sha256=r['initial_sha256'],
              schedule_sha256=r['schedule_sha256'],arm=arm,training=key,train_source=a['source_files'],
              panel=mode,updates=0,at=now(),source=rev,training_record=sha(src/'result.json'),deadline=None)
    put(path/'start.json',meta);folder=path/'recordings';folder.mkdir()
    raw=ref.simulate('keep_avg',mode,g.config(r['arm'],seed),file,folder,meta)
    put(path/'raw.json',raw)
    check(raw['ok'] and raw['new_native_steps']==23040000 and raw['requested']==384 and
        sha(folder/'commands.npz')==raw['metrics']['artifact_sha256'] and sha(folder/'native500.npz')==raw['native_sha'],'E12 data')
    summary=locked_score(folder,path/'score')
    put(path/'summary.json',summary)
    return dict(meta,positions=384,physical=384,status='scored',stops=summary['stops'],matrix=raw['metrics']['matrix_sha256'])

def main(k,mode,arm,seed):
    rev=revision();path=W/k
    check(os.environ.get('W61_SLOTS') and os.environ.get('CODEX_HOOK')=='0' and
        ROOT.name=='MCP-RL-p04-'+rev[:12] and (W/(k+'.issued')).read_text().strip()==rev,'frozen lease')
    path.mkdir(exist_ok=False)
    try:
        fn=train if mode in ('train','probe') else score
        r=fn(path,rev,mode,arm,seed)
        r.update(blocked=False)
    except Exception:
        err=traceback.format_exc()
        print(err,flush=True)
        r=dict(status='technical_error',blocked=True,error=err,physical=0,positions=0)
    put(path/'result.json',dict(r,id=k,source=rev,finished=now()))
if __name__=='__main__':main(*sys.argv[1:4],int(sys.argv[4]))
