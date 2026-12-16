"""Bind a new, explicit execution backend to one unissued P08 fit.

The scientific plan, package imports, score paths and native release tag belong
to the base runtime. The actual executable, its commit, and the approval hash
are recorded separately in the W61 ticket included in each release.
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import time
from types import SimpleNamespace

BASE = Path('/root/autodl-tmp')
REV = 'cb492185223528d1cd6bb95f3f61f1c129f7e9f2'
PLAN_SHA = '4a2573fc4f345aab669de6d4682b9e3ab4693344a9f677d9a7eeef0ea9ca600b'
OLD = BASE / ('MCP-RL-p04-' + REV[:12])
W = OLD / 'work/p04'
POOL = BASE / 'MCP-RL-w61-joint/work/w61/pool'
HERE = Path(__file__).resolve().parent
BACKEND = HERE.parents[1]
WORKER = HERE / 'fast_worker.py'
DEMAND = dict(cores=1., ram_gib=6., gpu_mib=5500, scratch_gib=1.)


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def git(root, *args):
    return sp.check_output(['git', '-C', str(root), *args], text=True).strip()


def provenance():
    check(Path.cwd() == OLD == OLD.resolve() and git(OLD, 'rev-parse', 'HEAD') == REV,
          'wrong base runtime')
    check(os.environ.get('CODEX_HOOK') == '0' and os.environ.get('P04_SHA') == REV
          and os.environ.get('W61_POOL') == str(POOL), 'wrong environment')
    rev = git(BACKEND, 'rev-parse', 'HEAD')
    check(BACKEND == BASE / ('MCP-RL-p04-' + rev[:12]) and BACKEND != OLD
          and HERE == BACKEND / 'scripts/p08', 'wrong execution runtime')
    for root in (OLD, BACKEND):
        check(not git(root, 'status', '--porcelain', '--untracked-files=no'), 'source drift')
    files = sorted(HERE.glob('fast_*.py')) + sorted(HERE.glob('v2_*.py')) + [HERE / 'fast_launch.sh']
    check(WORKER in files, 'worker missing')
    git(BACKEND, 'ls-files', '--error-unmatch', '--', *(str(f.relative_to(BACKEND)) for f in files))
    check(all(f.resolve() == f and f.is_file() for f in files), 'unexpected backend link')
    return rev, {str(f.relative_to(BACKEND)): digest(f.read_bytes()) for f in files}


def binding(job, mode, arm, seed, peer, approval, rev):
    path = Path(approval)
    check(path.is_absolute() and path.resolve() == path and path.is_file(), 'approval path')
    raw = path.read_bytes()
    permit = json.loads(raw)
    check(mode in ('graph', 'vector', 'both') and permit['mode'] == mode
          and permit['base_rev'] == REV and permit['backend_rev'] == rev, 'approval scope')
    check(permit.get('gate') and permit.get('peers',{}).get(job,'none')==peer
          and (mode=='graph' or permit['peers'].get(peer)==job), 'gate or peer mismatch')
    allowed = permit['allowed_jobs']
    check(isinstance(allowed, list) and all(isinstance(k, str) for k in allowed)
          and len(allowed) == len(set(allowed)) and job in allowed, 'not approved')
    encoded = (W / 'P08-learn/plan.json').read_bytes()
    check(digest(encoded) == PLAN_SHA, 'changed original registry')
    rows = json.loads(encoded)['rows']
    row = rows[job]
    check(job == f'P04-dev-P8-fit-{arm}-{seed}' and row['phase'] == 1
          and row['command'] == ['p08.train', job, 'train', arm, seed], 'not a later PPO fit')
    if mode == 'graph':
        check(peer == 'none', 'unexpected peer')
    else:
        check(peer != job and peer in allowed and peer in rows and rows[peer]['phase'] == 1
              and rows[peer]['command'][:3] == ['p08.train', peer, 'train'], 'invalid peer')
    command = ['python', '-B', '-u', '-m', *row['command']]
    executed = ['python', '-B', '-u', str(WORKER), job, mode, arm, seed, peer, approval]
    return dict(command=command, executed_command=executed, base_rev=REV,
                backend_rev=rev, mode=mode, peer=peer, approval=approval,
                approval_sha256=digest(raw), plan_sha256=PLAN_SHA)


def main(job, mode, arm, seed, peer, approval):
    # Running a script inside p08 would otherwise hide Python's standard queue.
    if Path(sys.path[0]).resolve() == HERE:
        del sys.path[0]
    import fcntl
    from w61 import lease

    check(lease.POOL == POOL and Path(lease.__file__).resolve() == OLD / 'scripts/w61/lease.py',
          'use the original W61 admission implementation')
    rev, files = provenance()
    meta = binding(job, mode, arm, seed, peer, approval, rev)
    jobs = POOL / 'jobs'
    ticket = jobs / (job + '.json')
    args = SimpleNamespace(job=job, runtime=OLD, slots=1, max_column_workers=1, **DEMAND)
    with (jobs / (job + '.lock')).open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        check(not ticket.exists() and not (W / job).exists() and
              not any(BASE.glob('MCP-RL-p04-*/work/p04/' + job + '.issued')), 'already issued')
        with (W / (job + '.issued')).open('x') as marker:
            marker.write(REV + '\n')
            marker.flush()
            os.fsync(marker.fileno())
        data = dict(job=job, runtime=str(OLD), slots_requested=1, registered=lease.stamp(),
                    owner_pid=os.getpid(), state='waiting', deadline=None,
                    wall_deadline_enabled=False, kill_on_conversation_end=False,
                    demand=DEMAND, backend_files=files, **meta)
        lease.write(ticket, data)
        while True:
            grant, snap = lease.claim(args)
            data.update(resource_sample=snap, sampled=lease.stamp())
            lease.write(ticket, data)
            if grant:
                break
            time.sleep(12)
        holding, chosen, groups = grant
        rc = 1
        with holding, (W / (job + '.log')).open('a') as log:
            try:
                check(provenance() == (rev, files) and digest(Path(approval).read_bytes()) ==
                      meta['approval_sha256'], 'approval or sources changed while waiting')
                ids = [n for n, _ in chosen]
                cpus = ','.join(str(c) for group in groups for c in group)
                fds = tuple(handle.fileno() for _, handle in chosen)
                env = dict(os.environ, W61_SLOTS=','.join(map(str, ids)), W61_PAIR_CPUS=json.dumps(groups),
                           S1_W58_PAIR_CPUS=json.dumps(groups), S1_W59_PAIR_CPUS=json.dumps(groups),
                           OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                           NUMEXPR_NUM_THREADS='1', P08_BACKEND_REV=rev, P08_FAST_PEER=peer,
                           P08_FAST_MODE=mode, P08_APPROVAL_SHA256=meta['approval_sha256'])
                child = sp.Popen(['taskset', '-c', cpus, *meta['executed_command']], cwd=OLD,
                                 env=env, pass_fds=fds, stdout=log, stderr=sp.STDOUT)
                data.update(state='running', pid=child.pid, slots=ids, cpu_groups=groups,
                            started=lease.stamp())
                try:
                    lease.write(ticket, data)
                finally:
                    # Do not publish a terminal ticket while the child can
                    # still advance or write outputs, even on a receipt I/O error.
                    child_rc = child.wait()
                rc = child_rc
            except Exception:
                import traceback
                traceback.print_exc(file=log)
            child_exited = time.time()
        lease.write(ticket, dict(data, state='ended', exit_code=rc, ended=lease.stamp(),
                                 child_exited_unix=child_exited, slots_released_unix=time.time()))
        return rc


if __name__ == '__main__':
    sys.exit(main(*sys.argv[1:]))
