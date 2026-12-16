"""Frozen P06 experiments on D57 in the shared W61 pool and P04 delivery namespace."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[k]='1'
from pathlib import Path
import sys,datetime,hashlib,json,subprocess,traceback
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
BASE=Path('/root/autodl-tmp')
W=ROOT/'work/p04'
POOL=BASE/'MCP-RL-w61-joint/work/w61/pool/jobs'
LF=HERE.parent/'p04/large'
sys.path[:0]=[str(LF),str(LF.parent/'force'),str(LF.parent/'transformers'),str(LF.parent/'medium'),str(ROOT/'scripts')]
PREFIX='P04-dev-S6-'
def check(ok,why):
    if not ok:raise ValueError(why)
def now():
    return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(timespec='seconds')
def sha(file):
    h=hashlib.sha256()
    with Path(file).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def revision():
    return subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
def read(f):return json.loads(Path(f).read_bytes())
def put(f,obj):
    temp=f.with_suffix(f'.{os.getpid()}.pending')
    temp.write_text(json.dumps(obj,sort_keys=True,ensure_ascii=False,allow_nan=False)+'\n')
    temp.replace(f)
def identity(tag):
    rev=revision()
    check(ROOT.parent==BASE and ROOT.name=='MCP-RL-p04-'+rev[:12],'not frozen checkout')
    check(os.getenv('W61_SLOTS') and os.getenv('CODEX_HOOK')=='0','pool required')
    path=W/(PREFIX+tag)
    check((W/(path.name+'.issued')).read_text().strip()==rev,'missing or changed issue')
    return path,rev
def complete(task):
    j=read(POOL/(task+'.json'))
    check(j['job']==task and j['state']=='ended' and j['exit_code']==0,'unclean dependency '+task)
    path=Path(j['runtime'])/'work/p04'/task
    r=read(path/'receipt.json')
    check(r.get('ok') and r['id']==task and path.parents[2].name=='MCP-RL-p04-'+r['source'][:12],'dependency metadata')
    return path,r
def run(tag,fn,*args):
    path,rev=identity(tag)
    path.mkdir(exist_ok=False)
    try:
        result=fn(path,rev,*args)
        check(result.get('ok') is True,'worker failed validation')
        files={str(f.relative_to(path)):sha(f) for f in path.rglob('*') if f.is_file() and f.name!='receipt.json'}
        result.update(id=path.name,source=rev,completed=now(),files=files,deadline=None,
                      wall_deadline_enabled=False,kill_on_conversation_end=False,simulation_only=True)
        put(path/'receipt.json',result)
        print('complete',path.name,flush=True)
    except Exception as e:
        put(path/'error.json',dict(id=path.name,source=rev,at=now(),message=str(e),traceback=traceback.format_exc()))
        raise
