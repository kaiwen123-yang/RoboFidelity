"""Out-of-process scoring of all final actors with the locked P04 baseline panels and full first failures."""
from p07.common import *
from p07 import gait as train
from p04 import e12_eval as ref,e12_score as scorer
from p03.cmd_common import provenance
import torch,time

def locked_score(src,out):
    check(src.resolve()!=out.resolve() and src.resolve() not in out.resolve().parents,'separate score tree')
    out.mkdir(exist_ok=False)
    final=scorer.outcome(src,out)
    check(final['stops']['n']==320 and final['all384']['n']==384,'retained denominator')
    return final

def evaluate(path,rev,arm,seed,panel):
    t0=time.perf_counter()
    check(panel in ref.PANELS and seed in train.SEEDS and arm in train.ARMS,'panel')
    task=PREFIX+f'gait-{arm}-{seed}'
    src,rec=complete(task);start=read(src/'start.json')
    file=src/'update-000512.pt'
    check(rec['arm']==arm and rec['training_complete']and rec['update']==512 and rec['optimizer_steps']==16384 and
          rec['seed']==seed and rec['checkpoint']['sha256']==sha(file) and rec['physics_steps']==838860800,'budget')
    check(start['driver']==sha(HERE/'gait.py') and start['support_source']==sha(HERE/'objectives.py')
          and start['prior_support']==sha(ROOT/'scripts/p06/support.py') and start['prior_train']==sha(ROOT/'scripts/p06/train.py'),'training code')
    state=torch.load(file,weights_only=True,map_location='cpu')
    check(state['treatment']==arm and state['arm']=='keep_avg','actor identity')
    check(all(v==start['source_files'][k]for k,v in provenance().items() if k!='source'),'physics drift')
    meta=dict(checkpoint_arm='keep_avg',seed=seed,checkpoint=sha(file),initial_sha256=rec['initial_sha256'],
              schedule_sha256=rec['schedule_sha256'],arm=arm,training=task,train_source=start['source_files'],
              panel=panel,updates=0,at=now(),source=rev,training_record=sha(src/'receipt.json'),deadline=None)
    put(path/'start.json',meta)
    put(path/'live.json',dict(phase='simulation',at=now()))
    original=PREFIX+f'panel-{arm}-{seed}-{panel}'
    check(original==path.name,'task identity')
    source=path/'recordings'
    source.mkdir()
    result=ref.simulate('keep_avg',panel,train.config(arm,seed),file,source,meta)
    check(result['ok'] and result['new_native_steps']==23040000 and result['requested']==384,'panel identity')
    put(path/'raw.json',result)
    put(path/'live.json',dict(phase='score',at=now()))
    check(sha(source/'commands.npz')==result['metrics']['artifact_sha256'] and sha(source/'native500.npz')==result['native_sha'],'recording digest')
    final=locked_score(source,path/'score')
    put(path/'summary.json',final)
    return dict(ok=True,original=original,arm=arm,seed=seed,panel=panel,task=task,checkpoint=meta['checkpoint'],
                matrix=result['metrics']['matrix_sha256'],training_source=rec['source'],decisions=600*384,
                physics_steps=result['new_native_steps'],stops=final['stops'],rule=scorer.RULE,
                primary='exchange_joint',elapsed_s=time.perf_counter()-t0)
if __name__=='__main__':
    a,n,p=sys.argv[1:]
    run(f'panel-{a}-{n}-{p}',evaluate,a,int(n),p)
