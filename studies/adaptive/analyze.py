"""Read local frozen input panels. Diagnostic gradients only, no optimizer."""
import sys,json,hashlib
import numpy as np
from pathlib import Path
import torch as t
from collect import nets,TH,mode
from p07.objectives import curvature
from torch.distributions import Normal
from torch.nn.utils import parameters_to_vector as pv
t.set_num_threads(1)
path=Path(sys.argv[1])
with np.load(path,allow_pickle=False) as npz:
    z={k:t.from_numpy(npz[k]) for k in npz.files}
actor,critic,aux,ls=nets()
T,N=z['old'].shape
assert N==32 and T==320 and not z['Hterm'].any() and not z['Fterm'].any() and not z['Lterm'].any()
a=.99*.95
def norm(x):return x.norm(dim=-1)
def diff(k,f):return z[k+f]-z['H'+f]
def td(k):return z[k+'r']+.99*z[k+'boot']-z['old']
def flips(k):return (diff(k,'sw')!=0)|(z[k+'lk']!=z['Hlk'])|(diff(k,'lab')[:,:,4:]!=0).any(-1)
def overview(k,ii):
    m=flips(k)[:,ii]
    return dict(swap=int((diff(k,'sw')[:,ii]!=0).sum()),lock=int((z[k+'lk'][:,ii]!=z['Hlk'][:,ii]).sum()),
        foot=int((diff(k,'lab')[:,ii,4:]!=0).any(-1).sum()),any_event=int(m.sum()),
        td_abs_mean=float((td(k)-td('H'))[:,ii].abs().mean()),
        r_abs_mean=float(diff(k,'r')[:,ii].abs().mean()),peak_force_diff=float(diff(k,'force')[:,ii].abs().max()),
        position_mm_p95=float(t.quantile(1000*norm(diff(k,'q')[:,ii,:3]),.95)),
        switch_episodes=int(m.any(0).sum()),switch_by_time=[int(c.sum()) for c in m.split(32)],
        td_abs_p99=float(t.quantile((td(k)-td('H'))[:,ii].abs(),.99)))
tr=slice(0,16);te=slice(16,32)
result=dict(data_hash=hashlib.sha256(path.read_bytes()).hexdigest(),model='8011 '+mode+' update 512',cpu='MuJoCo 4.0.0',
    input_ids=z['ids'].tolist(),stop_ranges=[z['plan'][:,3:5].int().amin(0).tolist(),z['plan'][:,3:5].int().amax(0).tolist()],
    dev={k:overview(k,tr) for k in 'LF'},test={k:overview(k,te) for k in 'LF'})
if 'Qterm' in z:
    assert not z['Qterm'].any()
    result['test']['Q']=overview('Q',te)
with t.no_grad():
    raw=z['raw'];o=z['obs'];h=actor[:-1](o)
    # Score of the actor output layer in each stored sample including bias.
    score=((raw-actor(o))/ls.exp().square()).unsqueeze(3)*t.cat((h,t.ones_like(h[:,:,:1])),2).unsqueeze(2)
    e=score.flatten(2).clone()
    for j in range(T):
        if j%32:e[j]+=a*e[j-1]
    strength=norm(e)
    gap=z['kin'][:,:,:,0].float();vz=z['kin'][:,:,:,1].float()
    future=gap+.02*vz
    phys=t.minimum(gap,future).amin(-1)
    # Fixed kNN estimator on development worlds. No low- or high-step outcome at inference.
    force=z['prev_force'].clamp(0,450)
    scale=t.tensor([.18,.32,.4]*4)
    features=t.cat([gap.clamp(-.01,.05)/.015,vz.clamp(-2,2),force/50,z['hist_mean']/50,z['hist_min']/50,
        z['held'][:,:,None]/101,z['stop'][:,:,None],z['last_sign'][:,:,None].float(),z['speed0'][:,:,None]*4,
        o[:,:,42:44],(raw.tanh()-o[:,:,28:40]),o[:,:,:12]+0.,z['cue'][:,:,None]],2)
    X=features[:,tr].flatten(0,1);Y=features[:,te].flatten(0,1)
    ids=t.cat([t.cdist(y,X).topk(32,largest=False,sorted=True).indices for y in Y.split(256)])
    def predict(v):return v[:,tr].flatten()[ids].mean(1).reshape(T,16)
    shift=(td('L')-td('H')).abs()
    sh=shift*strength
    def select(v):
        m=t.zeros_like(v,dtype=t.bool)
        return m.scatter_(1,t.argsort(v,dim=1,descending=True,stable=True)[:,:4],True)
    masks={'coarse':t.zeros((T,16),dtype=t.bool),
           'near_contact':select(-phys[:,te]),
           'physics_knn':select(predict(norm(diff('L','v')))),
           'signal_knn':select(predict(shift)),
           'score_knn':select(predict(shift)*strength[:,te]),
           'event_knn':select(predict(flips('L').float())),
           'event_history':select(((z['hist_min'][:,te]-TH).abs()+.01).reciprocal().amax(2)),
           'offline_td':select(shift[:,te]),
           'offline_score':select(sh[:,te]),
           'offline_state':select(norm(diff('L','v'))[:,te]),
           'fine':t.zeros((T,16),dtype=t.bool)}
    gen=t.Generator().manual_seed(228518)
    for j in range(32):masks['random'+str(j)]=select(t.rand(T,16,generator=gen))
    if 'Qterm' in z:masks['finer']=t.zeros((T,16),dtype=t.bool)
    masks['project']=t.ones((T,16),dtype=t.bool)
def gae(err):
    g=err.clone()
    for j in range(30,-1,-1):g[j]+=a*g[j+1]
    return (g-g.mean())/(g.std()+1e-8)
p=list(actor.parameters())
def gradient(x,act,err,lab):
    adv=gae(err)
    x=x.flatten(0,1);act=act.flatten(0,1)
    pol=Normal(actor(x),ls.exp())
    log=pol.log_prob(act).sum(-1)
    ratio=(log-log.detach()).exp()
    loss=-(ratio*adv.flatten()).mean()
    y=aux(t.cat([actor[:-1](x),act.tanh()],1))
    other=.30*(y-lab.flatten(0,1)).square().mean()
    band=.25*curvature(actor,x,t.arange(len(x)),t.zeros(len(x),dtype=t.bool),16,scale)
    pg=pv(t.autograd.grad(loss,p,retain_graph=True))
    allg=pv(t.autograd.grad(loss+other+band,p))
    return pg.double(),allg.double()
def cosine(x,y):
    return float(t.nn.functional.cosine_similarity(x,y,dim=0))
def rel(x,y):return float((x-y).norm()/y.norm())
def qt(x):return [float(v) for v in np.percentile(x,[0,25,50,75,100])]
bench={key:[] for key in masks}
alt={key:[] for key in masks}
for i in range(0,T,32):
    s=slice(i,i+32)
    x,act=o[s,te],raw[s,te]
    ref=td('H')[s,te];target=z['Hlab'][s,te]
    rg,rfull=gradient(x,act,ref,target)
    altref='Q' if 'Qterm' in z else 'F'
    _,altfull=gradient(x,act,td(altref)[s,te],z[altref+'lab'][s,te])
    for key,mask in masks.items():
        m=mask[s];k={'fine':'F','finer':'Q'}.get(key,'L')
        err=t.where(m,ref,td(k)[s,te]);lab=t.where(m[:,:,None],target,z[k+'lab'][s,te])
        pg,ag=gradient(x,act,err,lab)
        alt[key].append(rel(ag,altfull))
        bench[key].append([rel(pg,rg),cosine(pg,rg),rel(ag,rfull),cosine(ag,rfull),
                       int((flips(k)[s,te]&~m).sum()),float((err-ref).abs().sum())])
result['estimator']='each 32x16 block at frozen weights, first unclipped surrogate, actor all layers'
result['columns']=['pg_rel','pg_cos','actor_rel','actor_cos','event_miss','sum_abs_td']
result['budget']='4 of 16 per action except full coarse and fine'
result['methods']={}
for k,v in bench.items():
    if k.startswith('random'):continue
    d=np.asarray(v)
    result['methods'][k]=dict(pg_rel=qt(d[:,0]),pg_cos=qt(d[:,1]),actor_rel=qt(d[:,2]),actor_cos=qt(d[:,3]),
        missed_events=int(sum(d[:,4])),sum_abs_td=sum(d[:,5]),blocks=v)
d=np.array([v for k,v in bench.items() if k.startswith('random')])
result['random_summary']=dict(median_by_block=np.median(d,axis=0).tolist(),
     mean_missing=float(d[:,:,4].sum(1).mean()),mean_abs_td=float(d[:,:,5].sum(1).mean()),
     median_actor_rel_by_draw=qt(np.median(d[:,:,2],axis=1)),median_cos_by_draw=qt(np.median(d[:,:,3],axis=1)),
     median_pg_rel_by_draw=qt(np.median(d[:,:,0],axis=1)))
for k,v in bench.items():
    if k.startswith('random'):continue
    r=result['methods'][k]
    r['beats_median_random_blocks']=int((np.array(v)[:,2]<np.median(d[:,:,2],axis=0)).sum())
    print(k,'actor L2',round(r['actor_rel'][2],5),'cos',round(r['actor_cos'][2],6),'misses',r['missed_events'],'wins',r['beats_median_random_blocks'])
print('test',result['test'])
print('random',result['random_summary']['median_actor_rel_by_draw'])
result['alt_reference']=altref
result['alt_actor_rel']={k:qt(v) for k,v in alt.items() if not k.startswith('random')}
result['alt_actor_rel']['random_medians']=qt([np.median(v) for k,v in alt.items() if k.startswith('random')])
result['event_counts']={k:dict(swap=int(z[k+'sw'][:,te].sum()),lock=int(z[k+'lk'][:,te].sum()))for k in 'LHFQ' if k+'sw' in z}
result['missing_by_arm']={k:{e:int(((~mask)&(z['L'+e][:,te]!=z['H'+e][:,te])).sum())for e in ('sw','lk')} for k,mask in masks.items() if k not in ('fine','finer')}
result['oracle_limit']='offline scores use outcomes and are not feasible controllers or guaranteed optima'
result['alteration']='alternate reference uses the same H prefixes and the original H-oriented masks'
Path(sys.argv[2] if len(sys.argv)>2 else 'pilot.json').write_text(json.dumps(result,indent=1,allow_nan=False)+'\n')
