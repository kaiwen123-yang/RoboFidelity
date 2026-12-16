"""Post hoc sensitivity and transfer, using the same stored panels. No optimizer.
Run after analyze.py as indicated in the report. KNN targets for the transfer arm
come exclusively from the first 16 coupled episodes, even when testing peak."""
import sys,os,numpy as np,torch as t, json
from pathlib import Path
from collect import nets,mode
from torch.distributions import Normal
from torch.nn.utils import parameters_to_vector as pv
from p07.objectives import curvature
t.set_num_threads(1)
folder=Path(sys.argv[1])
def load(name):
    with np.load(folder/('sensitivity_'+name+'.npz'),allow_pickle=False) as f:return {k:t.from_numpy(f[k]) for k in f.files}
dev=load('sync')
z=load('check') if mode=='peak' else dev
actor,critic,aux,ls=nets()
T=320
def td(b,k):return b[k+'r']+.99*b[k+'boot']-b['old']
def lab(b,k):return b[k+'lab']
def swap(b,k):return b[k+'sw']
def feat(b):
    o=b['obs']
    return t.cat([b['kin'][:,:,:,0].float().clamp(-.01,.05)/.015,b['kin'][:,:,:,1].float().clamp(-2,2),
        b['prev_force'].clamp(0,450)/50,b['hist_mean']/50,b['hist_min']/50,
        b['held'][:,:,None]/101,b['stop'][:,:,None],b['last_sign'][:,:,None].float(),b['speed0'][:,:,None]*4,
        o[:,:,42:44],(b['raw'].tanh()-o[:,:,28:40]),o[:,:,:12],b['cue'][:,:,None]],2)
X=feat(dev)[:,:16].flatten(0,1)
Y=feat(z)[:,16:].flatten(0,1)
ids=t.cat([t.cdist(y,X).topk(32,largest=False,sorted=True).indices for y in Y.split(256)])
def pred(d):return d[:,:16].flatten()[ids].mean(1).reshape(T,16)
def sel(v):
    m=t.zeros_like(v,dtype=t.bool)
    return m.scatter_(1,t.argsort(v,dim=1,descending=True,stable=True)[:,:4],True)
raw=z['raw'][:,16:];o=z['obs'][:,16:]
with t.no_grad():
    h=actor[:-1](o)
    s=((raw-actor(o))/ls.exp().square()).unsqueeze(3)*t.cat([h,t.ones_like(h[:,:,:1])],2).unsqueeze(2)
    e=s.flatten(2).clone()
    for j in range(T):
        if j%32:e[j]+=.99*.95*e[j-1]
    strength=e.norm(dim=2)
p=list(actor.parameters())
def grad(i,err,labels):
    x=o[i:i+32].flatten(0,1);a=raw[i:i+32].flatten(0,1)
    g=err[i:i+32].clone()
    for j in range(30,-1,-1):g[j]+=.99*.95*g[j+1]
    g=(g-g.mean())/(g.std()+1e-8)
    l=Normal(actor(x),ls.exp()).log_prob(a).sum(-1)
    loss=-((l-l.detach()).exp()*g.flatten()).mean()
    other=.30*(aux(t.cat([actor[:-1](x),a.tanh()],1))-labels[i:i+32].flatten(0,1)).square().mean()
    band=.25*curvature(actor,x,t.arange(len(x)),t.zeros(len(x),dtype=t.bool),16,t.tensor([.18,.32,.4]*4))
    return pv(t.autograd.grad(loss+other+band,p)).double()
def grads(e,y):
    return t.stack([grad(i,e,y) for i in range(0,T,32)])
def qs(a):return [float(x) for x in np.percentile(a,[0,25,50,75,100])]
refs='LHFQ' if mode=='coupled' else 'LHF'
tr={k:td(z,k)[:,16:] for k in refs}; labs={k:lab(z,k)[:,16:]for k in refs}
baseline={k:grads(tr[k],labs[k]) for k in refs}
def metric(x,y):
    e=((x-y).norm(dim=1)/y.norm(dim=1)).numpy()
    co=t.nn.functional.cosine_similarity(x,y,dim=1).numpy()
    return dict(rel=qs(e),cosine=qs(co),blocks=e.tolist())
ret=dict(mode=mode,all={k:{r:metric(x,y)for r,y in baseline.items()}for k,x in baseline.items()},alloc={},components={})
# Fixed-batch decomposition at H, replacing one family at a time.
for k in refs:
    if k=='H':continue
    e=tr['H'];y=labs['H']
    sw=1.6*(swap(z,k)-swap(z,'H'))[:,16:]*(~z['stop'][:,16:])
    dr=(z[k+'r']-z['Hr'])[:,16:];dv=.99*(z[k+'boot']-z['Hboot'])[:,16:]
    assert not z[k+'term'].any() and not z['Hterm'].any()
    ret['components'][k]={name:metric(grads(u,w),baseline['H'])for name,(u,w) in
        dict(only_labels=(e,labs[k]),only_swap=(e+sw,y),only_boot=(e+dv,y),
             all_reward=(e+dr,y),all_but_swap=(tr[k]-sw,labs[k]),all=(tr[k],labs[k])).items()}
# Treat Q as a numerical audit, not truth. H costs twice L and F costs four times L.
for high in 'HF':
    proxy=(td(dev,'L')-td(dev,high)).abs()
    gain=(td(dev,'L')-td(dev,'Q')).abs()-(td(dev,high)-td(dev,'Q')).abs()
    vel=(dev['Lv']-dev['Qv']).norm(dim=2)-(dev[high+'v']-dev['Qv']).norm(dim=2)
    methods={'td':pred(proxy),'score':pred(proxy)*strength,'net':pred(gain),'net_score':pred(gain)*strength,
             'vel_net':pred(vel),'vel':pred((dev['Lv']-dev[high+'v']).norm(dim=2))}
    if 'Q' in refs:
        methods['offline_net']=(tr['L']-tr['Q']).abs()-(tr[high]-tr['Q']).abs()
    record={}
    for name,risk in methods.items():
        mask=sel(risk);assert (mask.sum(1)==4).all()
        mix=grads(t.where(mask,tr[high],tr['L']),t.where(mask[...,None],labs[high],labs['L']))
        record[name]={ref:metric(mix,baseline[ref])for ref in refs if ref!='L'}
    rng=t.Generator().manual_seed(228518)
    random=[]
    for rep in range(32):
        mask=sel(t.rand(T,16,generator=rng))
        mix=grads(t.where(mask,tr[high],tr['L']),t.where(mask[...,None],labs[high],labs['L']))
        random.append({ref:metric(mix,baseline[ref])for ref in refs if ref!='L'})
    record['random']={}
    for ref in refs[1:]:
        block=np.median([row[ref]['blocks'] for row in random],axis=0)
        record['random'][ref]=dict(rel=qs([row[ref]['rel'][2]for row in random]),blocks=block.tolist())
        for name in methods:record[name][ref]['wins']=int((np.array(record[name][ref]['blocks'])<block).sum())
    ret['alloc'][high]=record
if mode=='coupled':
    a=load('v1')
    ret['clock_control']={k:int((a[k][:,16:]!=dev[k][:,16:]).sum())for k in ('Hq','Hv','obs','raw','Hforce','Hsw','Hlk','Hlab','Hr')}
    ret['clock_actor']=metric(grads(td(a,'H')[:,16:],a['Hlab'][:,16:]),baseline['H'])
for k,a in ret['components'].items():print(k,{n:round(r['rel'][2],4)for n,r in a.items()})
for high,a in ret['alloc'].items():print(mode,high,{k:[round(m[r]['rel'][2],4)for r in refs[1:]]for k,m in a.items()})
Path('robust_'+mode+'.json').write_text(json.dumps(ret,indent=1,allow_nan=False)+'\n')
