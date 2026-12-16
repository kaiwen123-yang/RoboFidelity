"""Versioned P08 qualification, under one bounded W61 lease after incumbent GPUs.
All native jobs keep their existing identities. No optimizer state is reused."""
from pathlib import Path
import os,sys,traceback,gc,json
from p07.common import ROOT,W,read,now,put,revision,check,sha
from p08.fast_lease import OLD,REV
from p08.fast_gate import environment
from p08.v2_manager import GATE,J,REQUIRED
CFG=ROOT/'experiments/terrain_memory/p08/accel_v2.json'
def sentinel(match):
    # Candidate-only positive flips would bias the endpoint too. The first
    # independent local ABBA follow-up confirmed the direction for world 338.
    cases=match['models']['peak']['cases']
    index=338-64
    rows={k:{n:cases[k][n][index] for n in ('strict','speed','restart_margin_mps')}
          for k in ('a','repeat','batch')}
    ok=all(len({v[key] for v in rows.values()})==1 for key in ('strict','speed'))
    return dict(world=338,values=rows,passed=ok)

def benchmark(out,rev):
    import torch
    from p02x import gpu
    from p08 import v2_graph_bench,v2_graph_test,v2_train,v2_physics,v2_limits,v2_batch,v2_closed,fast_vector_test
    plan=read(CFG)
    for p,h in plan['tested_files'].items():check(sha(ROOT/p)==h,'untested source '+p)
    for p in plan['pinned']:check(sha(ROOT/p)==sha(OLD/p),'base changed '+p)
    check(plan['base_rev']==REV and sys.flags.optimize==0,'identity')
    check(torch.cuda.is_available() and torch.cuda.device_count()==1,'target device')
    env=dict(device=torch.cuda.get_device_name(),torch=str(torch.__version__),mjwarp=gpu.mw.__version__,
             mujoco=gpu.mj.__version__,warp=gpu.wp.__version__,source=rev,load=environment())
    put(out/'environment.json',env)
    check('RTX PRO 6000' in env['device'] and env['torch'].startswith('2.8.0') and
          env['mjwarp']==env['mujoco']=='4.0.0' and env['warp']=='1.20.0','D57 software drift')
    checks={}
    def update(key):
        put(out/'live.json',dict(at=now(),phase=key,checks=checks))
        print(now(),key,flush=True)
    update('vector policy, reset and Adam equality')
    with v2_batch.enabled():fast_vector_test.test(use_cuda=True,qualification=True)
    checks['optimizer']=True
    # The update-only route is independent of the changed physical batch.
    # Passing one of the two paths never suppresses a failure record in the other.
    from p08 import v2_single
    check(plan['eligible']==['vector','graph'],'qualification order')
    update('fixed-input PPO checks')
    with v2_batch.enabled():fixture=v2_graph_test.test(cuda=True,qualification=True)
    put(out/'graph_fixture.json',fixture)
    b=v2_graph_bench.benchmark(True,12);put(out/'graph_only.json',b)
    arithmetic=b['exact'] and b['wall']['ratio']>=1.05
    samples=[]
    for seed in plan['target_physics']:
        update('open-loop '+str(seed))
        samples.append(v2_physics.one(seed))
        put(out/'physical.json',samples)
    stats=v2_limits.judge(samples)
    put(out/'physical_checks.json',stats)
    checks['physics']=stats['passed']
    if checks['physics']:
        # Frozen 8011 must pass on the actual target before looking at the
        # independent 8012 cohort. Reversed batch order for the latter.
        for seed in (8011,8012):
            update('frozen closed loop '+str(seed))
            actors={};expected={}
            for arm in v2_closed.SHA:
                job=f'P04-dev-P8-fit-{arm}-{seed}'
                src=OLD/'work/p04'/job
                t=read(J/(job+'.json'))
                r=read(src/'result.json')
                actors[arm]=src/'update-000512.pt'
                expected[arm]=r['checkpoint']['sha256']
                check(t['state']=='ended' and t['exit_code']==0 and t['runtime']==str(OLD) and
                      r['id']==job and r['source']==REV and not r['blocked'] and r['update']==512
                      and r['actual_arm']==arm and r['training_complete'] and sha(actors[arm])==expected[arm],
                      'original learner receipt '+job)
                if seed==8011:check(expected[arm]==v2_closed.SHA[arm],'changed reference')
            match=v2_closed.run(actors,seed=seed,expected=expected,swap=seed==8012)
            put(out/f'closed_{seed}.json',match)
            checks['closed']=match['passed'] and all(
                m[x]['warning']['a']==m[x]['warning']['b']==0
                for m in match['models'].values() for x in ('aa','ab','a2b'))
            if seed==8011:
                guard=sentinel(match)
                put(out/'world_338.json',guard)
                checks['sentinel']=guard['passed']
                checks['closed'] &= checks['sentinel']
            if not checks['closed']:break
    if checks.get('closed'):
        update('pair versus parallel')
        gc.collect();torch.cuda.empty_cache()
        result=v2_train.run(out,tuple(plan['target_seeds']),reverse=True,use_graph=arithmetic)
        checks['training']=result['vector']['training_ok']
        checks['speed']=result['vector']['parallel']['pass']
        include=bool(arithmetic and result['update_graph']['passed'] and result['incremental']['passed'])
        # Retain a matched concurrent baseline on both sides. Shorter Python
        # startup cannot substitute for lower steady training time.
        clocks=read(out/'paired.json')
        a=min(clocks[k]['elapsed_including_processes'] for k in ('base0','base1'))
        checks['speed'] &= clocks['vector']['elapsed_including_processes']<a
        if include:include=clocks['update_graph']['elapsed_including_processes']<a
        if all(checks.values()):
            if include:checks.update(fixture=True,arithmetic=True,incremental=True)
            return 'vector',checks,include
    put(out/'vector_refused.json',dict(at=now(),checks=checks))
    checks=dict(optimizer=True,fixture=True,arithmetic=arithmetic)
    if arithmetic:
        update('independent learners ABBA')
        gc.collect();torch.cuda.empty_cache()
        result=v2_single.run(out/'independent',tuple(plan['single_seeds']))
        checks.update(training=result['training_ok'],speed=result['speed_ok'])
        if all(checks.values()):return 'graph',checks,True
    return 'native',checks,False

def main():
    rev=revision();out=W/GATE
    check(os.environ.get('W61_SLOTS') and os.environ.get('CODEX_HOOK')=='0' and
          ROOT.name=='MCP-RL-p04-'+rev[:12] and (W/(GATE+'.issued')).read_text().strip()==rev,'lease')
    out.mkdir()
    try:
        mode,checks,graph=benchmark(out,rev)
        ok=(mode in REQUIRED and REQUIRED[mode]<=checks.keys() and all(x is True for x in checks.values()))
        r=dict(status='qualified' if ok else 'retain_native',mode=mode if ok else 'native',
               update_graph=graph if ok else False,checks=checks,final_load=environment())
    except Exception:
        error=traceback.format_exc();print(error,flush=True)
        r=dict(status='technical_error',mode='native',checks={'execution':False},error=error,update_graph=False)
    put(out/'result.json',dict(r,id=GATE,at=now(),source=rev,protocol_sha=sha(CFG),production=False,
        files={str(f.relative_to(out)):sha(f)for f in out.rglob('*')if f.is_file()}))
    print(now(),r['status'],r['mode'],r['checks'],flush=True)
if __name__=='__main__':main()
