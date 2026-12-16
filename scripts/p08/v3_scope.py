"""Explicit scope for offline profiling or a future standalone W61 control.
No submission, queue flag, process signal or route selection.
"""
from contextlib import contextmanager
from pathlib import Path
import os,sys
from contextvars import ContextVar
from p07.common import ROOT,W,BASE,POOL,read,revision,check

JOB='P04-dev-P8-speed-check-03'
active=ContextVar('p08_v3_lab',default=False)

def require_lab():
    check(os.getenv('CODEX_HOOK')=='0','no remote assistant')
    if os.getenv('W61_SLOTS')=='local-dev-5080':
        check(ROOT.parent!=BASE and not ROOT.is_relative_to(BASE) and os.getenv('W61_POOL')!=str(POOL.parent),'local development marker on server')
        return
    check(active.get() and os.getenv('W61_SLOTS'),'dedicated future development ticket required')

@contextmanager
def target(*,child=False,stage='gate'):
    from p08.v3_plan import task
    from p08.v3_barrier import verify_barrier
    import time
    check(sys.flags.optimize==0 and os.getenv('CODEX_HOOK')=='0' and os.getenv('W61_SLOTS')
          and ROOT.parent==BASE and ROOT==Path.cwd()==ROOT.resolve(),'standalone frozen tree only')
    rev=revision()
    name,cost,args=task(stage)
    check(ROOT.name=='MCP-RL-p04-'+rev[:12] and (W/(name+'.issued')).read_text().strip()==rev,'identity')
    ticket=POOL/(name+'.json')
    t=read(ticket)
    # W61 writes the running PID immediately after spawning the task.
    while t['state']=='waiting' and t['owner_pid']==os.getppid() and not child:
        time.sleep(.05)
        t=read(ticket)
    pid=os.getppid() if child else os.getpid()
    check(t['state']=='running' and t['runtime']==str(ROOT) and t['job']==name
          and t['command']==['python','-B','-u','-m',*args] and t['pid']==pid
          and t['demand']==dict(zip(('cores','ram_gib','gpu_mib','scratch_gib'),cost))
          and t['slots']==list(map(int,os.environ['W61_SLOTS'].split(','))),'wrong W61 study lease')
    if not child:
        verify_barrier(rev)
        for f in POOL.glob('P04-dev-P8-*.json'):
            if f.stem!=name:check(read(f)['state']=='ended','other P08 work pending')
    token=active.set(True)
    try:yield rev
    finally:active.reset(token)
