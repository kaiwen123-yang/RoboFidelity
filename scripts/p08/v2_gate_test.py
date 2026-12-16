"""Exercise route selection without a CUDA context, W61 pool or real queue."""
import contextlib as ctx
import sys,os,tempfile,types
from pathlib import Path
from unittest.mock import patch
from p08 import v2_gate as g
from p07.common import put,read

def mock_gate(folder,case):
    top=Path(folder)
    root=top/'MCP-RL-p04-0123456789ab'
    jobs=top/'tickets';jobs.mkdir()
    base=top/'old'
    out=root/'work/p04';out.mkdir(parents=True)
    cfg=root/'test.json'
    rev='0123456789ab'+'0'*28
    put(cfg,dict(base_rev=g.REV,pinned=[],tested_files={},eligible=['vector','graph'],
                 target_physics=[8201,8202,8203,8204,8205,8206],target_seeds=[8125,8126],single_seeds=[8129,8130]))
    (out/(g.GATE+'.issued')).write_text(rev)
    actors={}
    for k in ('coupled','peak'):
        for seed in (8011,8012):
            j=f'P04-dev-P8-fit-{k}-{seed}'
            d=base/'work/p04'/j;d.mkdir(parents=True)
            f=d/'update-000512.pt';f.write_bytes(j.encode())
            put(jobs/(j+'.json'),dict(state='ended',exit_code=0,runtime=str(base)))
            put(d/'result.json',dict(checkpoint={'sha256':g.sha(f)},source=g.REV,id=j,actual_arm=k,blocked=False,
                                     training_complete=True,update=512))
            if seed==8011:actors[k]=g.sha(f)
    def closed(paths,seed,expected,swap):
        assert swap==(seed==8012) and all(g.sha(paths[k])==expected[k] for k in actors)
        ok=not (case=='refused' and seed==8011 or case=='fresh_fail' and seed==8012)
        models={k:{t:dict(warning=dict(a=0,b=0)) for t in ('aa','ab','a2b')}for k in actors}
        models['peak']['cases']={key:dict(strict=[False]*320,speed=[False]*320,restart_margin_mps=[-.1]*320)
                                for key in ('a','repeat','batch')}
        if case=='flip':models['peak']['cases']['batch']['speed'][338-64]=True
        return dict(passed=ok,models=models)
    def vector(d,seeds,*,reverse,use_graph):
        assert reverse and tuple(seeds)==(8125,8126)
        put(d/'paired.json',{k:dict(elapsed_including_processes=v)for k,v in zip(
            ('base0','base1','vector','update_graph'),(10,11,7,6))})
        return dict(vector=dict(training_ok=True,parallel={'pass':case!='slow_vector'}),
                    update_graph=dict(passed=True),incremental=dict(passed=case!='vector_only'))
    def single(d,seeds):
        assert tuple(seeds)==(8129,8130)
        return dict(training_ok=True,speed_ok=case!='refused')
    n=types.SimpleNamespace
    def device():
        if case=='error':raise ValueError('simulated refusal')
        return 'RTX PRO 6000'
    cuda=n(is_available=lambda:True,device_count=lambda:1,get_device_name=device,empty_cache=lambda:None)
    fixture=n(test=lambda **kw:dict(ok=True))
    gpu=n(mw=n(__version__='4.0.0'),mj=n(__version__='4.0.0'),wp=n(__version__='1.20.0'))
    hooks=dict(v2_graph_test=fixture,fast_vector_test=fixture,v2_graph_bench=n(benchmark=lambda *_:
        dict(exact=case!='arithmetic',wall=dict(ratio=2.))),v2_train=n(run=vector),v2_physics=n(one=int),
        v2_limits=n(judge=lambda x:dict(passed=case!='physics')),v2_batch=n(enabled=ctx.nullcontext),
        v2_closed=n(run=closed,SHA=actors),v2_single=n(run=single))
    with ctx.ExitStack() as stack:
        import p08,p02x
        stack.enter_context(patch.dict(os.environ,CODEX_HOOK='0',W61_SLOTS='fixture'))
        stack.enter_context(patch.dict(sys.modules,torch=n(cuda=cuda,__version__='2.8.0')))
        stack.enter_context(patch.multiple(g,revision=lambda:rev,environment=lambda:{},ROOT=root,W=out,J=jobs,OLD=base,CFG=cfg))
        stack.enter_context(patch.object(p02x,'gpu',gpu,create=True))
        for k,v in hooks.items():stack.enter_context(patch.object(p08,k,v,create=True))
        g.main()
    r=read(out/g.GATE/'result.json')
    assert r['protocol_sha']==g.sha(cfg) and r['production'] is False
    if case=='refused':assert r['status']=='retain_native'
    if case=='error':assert r['status']=='technical_error'
    if case=='fresh_fail':assert 'closed_8012.json' in r['files'] and 'vector_refused.json' in r['files']
    if r['status']=='qualified':assert all(r['checks'].values())
    return r['mode'],r['update_graph']

if __name__=='__main__':
    for name,expected in [('both',('vector',True)),('vector_only',('vector',False)),
        ('arithmetic',('vector',False)),('physics',('graph',True)),('fresh_fail',('graph',True)),
        ('flip',('graph',True)),('slow_vector',('graph',True)),('refused',('native',False)),('error',('native',False))]:
        with tempfile.TemporaryDirectory() as d:
            actual=mock_gate(d,name)
            assert actual==expected,(name,actual,expected)
            print('PASS',name,actual)
