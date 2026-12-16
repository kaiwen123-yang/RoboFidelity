"""In-memory P08 learn dispatch adapter, preserving the frozen queue and all holds.

Run from the base checkout with PYTHONPATH=its scripts directory. The controller
owns HOLD throughout handoff. This adapter cannot create or remove that flag.
--check reads the registration, receipts and lock owner. --self-test is local.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
if sys.path and Path(sys.path[0]).resolve() == HERE:
    del sys.path[0]  # keep p08/queue.py out of the stdlib import path

_spec = importlib.util.spec_from_file_location('p08_lease_binding', HERE / 'fast_lease.py')
lease = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lease)
check = lease.check
Q = lease.W / 'P08-learn'
LOCK = lease.POOL / 'p08-learn.lock'
LAUNCH = str(HERE / 'fast_launch.sh')


def owns_lock(pid):
    """Linux flock ownership, including the actual slot-lock inode."""
    if not isinstance(pid, int) or pid <= 0:
        return False
    proc = Path('/proc') / str(pid)
    try:
        for fd in (proc / 'fd').iterdir():
            try:
                if fd.samefile(LOCK):
                    lines = (proc / 'fdinfo' / fd.name).read_text().splitlines()
                    if any(line.startswith('lock:') and 'FLOCK' in line and 'WRITE' in line
                           for line in lines):
                        return True
            except (FileNotFoundError, ProcessLookupError):
                continue
    except (FileNotFoundError, ProcessLookupError):
        pass
    return False


def fit(row):
    return row['phase'] == 1 and row['command'][:3] == ['p08.train', row['job'], 'train']


def validate(permit, rev, rows):
    mode = permit['mode']
    check(permit['backend_rev'] == rev and permit['base_rev'] == lease.REV
          and mode in ('graph', 'vector', 'both'), 'approval revisions or mode')
    jobs = permit['allowed_jobs']
    check(isinstance(jobs, list) and jobs and all(j in rows and fit(rows[j]) for j in jobs)
          and len(jobs) == len(set(jobs)), 'approval jobs')
    peers = permit.get('peers', {})
    for j in jobs:
        if mode == 'graph':
            check(peers.get(j, 'none') == 'none', 'unexpected graph peer')
        else:
            other = peers[j]
            check(other != j and other in jobs and peers[other] == j, 'asymmetric peer mapping')


def native(row):
    return ['bash', 'scripts/p04/launch.sh', row['job'], *map(str, row['cost']), *row['command']]


class Dispatch:
    """Only queue.sp is replaced. Python's subprocess module stays unchanged."""
    def __init__(self, original, rows, approval, permit, sha):
        self.original = original
        self.rows = rows
        self.path = approval
        self.permit = permit
        self.sha = sha
        self.disabled = False

    def __getattr__(self, key):
        return getattr(self.original, key)

    def command(self, argv):
        check(len(argv) >= 3 and argv[2] in self.rows, 'unregistered queue command')
        j = argv[2]
        row = self.rows[j]
        check(argv == native(row), 'base command drift')
        if not fit(row) or j not in self.permit['allowed_jobs']:
            return argv
        # DISABLE is one-way within this process. Never re-route an existing
        # lease, even if a later worker fails or the approval is withdrawn.
        if os.path.lexists(self.path.parent / 'DISABLE'):
            self.disabled = True
        try:
            if self.path.resolve() != self.path or lease.digest(self.path.read_bytes()) != self.sha:
                self.disabled = True
        except OSError:
            self.disabled = True
        if self.disabled:
            return argv
        arm, seed = row['command'][-2:]
        peer = self.permit.get('peers', {}).get(j, 'none')
        return ['bash', LAUNCH, j, self.permit['mode'], arm, seed, peer, str(self.path)]

    def Popen(self, argv, *args, **kwargs):
        selected = self.command(argv)
        print(json.dumps(dict(job=argv[2], fast=selected != argv, disabled=self.disabled,
                              approval_sha256=self.sha)), flush=True)
        # A failed launch is never followed by a second launch for the same ID.
        return self.original.Popen(selected, *args, **kwargs)


def inspect(q, rows, approval, rev, files, permit, sha):
    """Verify both native and delegated leases without altering queue state."""
    state = q.read(Q / 'status.json')
    check(state['registry'] == q.sha(Q / 'plan.json') == lease.PLAN_SHA and
          state['source'] == lease.REV and set(state['tasks']) == set(rows), 'registry mismatch')
    marker = approval.parent / 'fast_manager_state.json'
    previous = q.read(marker) if marker.exists() else {}
    resume = bool(previous) and previous.get('backend_rev') == rev and previous.get('approval_sha256') == sha
    check(not previous or resume, 'incompatible prior handoff')
    counts = dict(base_tickets=0, fast_tickets=0, phase0_done=0, phase1_new=0, phase1_fit_new=0)
    for j, row in rows.items():
        t = state['tasks'][j]
        stage = t['stage']
        folder = lease.W / j
        ticket = q.J / (j + '.json')
        issued = lease.W / (j + '.issued')
        if row['phase'] == 0 and stage == 'done':
            counts['phase0_done'] += 1
        if stage == 'new':
            check(not ticket.exists() and not issued.exists() and not folder.exists(), 'ambiguous new job ' + j)
            if row['phase'] == 1:
                counts['phase1_new'] += 1
                counts['phase1_fit_new'] += int(fit(row))
            continue
        if stage == 'blocked':
            continue
        if stage in ('issued', 'submitted') and not ticket.exists():
            # Queue.main cannot reconstruct an in-flight pre-registration child.
            raise ValueError('registration not yet visible: ' + j)
        rec = q.read(ticket)
        check(rec['job'] == j and rec['runtime'] == str(lease.OLD)
              and issued.read_text().strip() == lease.REV
              and rec['command'] == ['python', '-B', '-u', '-m', *row['command']], 'ticket ' + j)
        if 'executed_command' in rec:
            peer = permit.get('peers', {}).get(j, 'none')
            expected = lease.binding(j, permit['mode'], *row['command'][-2:], peer, str(approval), rev)
            check(resume and rec['backend_files'] == files and rec['demand'] == lease.DEMAND
                  and all(rec.get(key) == value for key, value in expected.items()), 'backend binding ' + j)
            counts['fast_tickets'] += 1
        else:
            counts['base_tickets'] += 1
        if stage == 'done':
            check(rec['state'] == 'ended' and rec['exit_code'] == 0 and
                  t['lease'] == q.sha(ticket) and t['result'] == q.sha(folder / 'result.json'),
                  'closed receipt ' + j)
        elif rec['state'] != 'ended':
            check((Path('/proc') / str(rec['owner_pid'])).is_dir(), 'missing W61 owner ' + j)
    pid = previous.get('manager_pid')
    initial = counts['phase1_new'] == 128 and not state['active']
    ready = (counts['phase0_done'] == 16 and (initial or resume) and
             not state['issues'] and not state.get('finished'))
    return dict(**counts, ready=ready, hold=(Q / 'HOLD').is_file(), prior_handoff=resume,
                manager_pid=pid, owns_lease_lock=owns_lock(pid),
                disabled=os.path.lexists(approval.parent / 'DISABLE'),
                base_rev=lease.REV, backend_rev=rev, approval_sha256=sha, approval=str(approval))


def manage(approval, read_only):
    # Imports of p08.queue and p08.training_plan must resolve to the old checkout.
    from p08 import queue as q, training_plan
    check(Path(q.__file__).resolve() == lease.OLD / 'scripts/p08/queue.py' and
          Path(training_plan.__file__).resolve() == lease.OLD / 'scripts/p08/training_plan.py',
          'base module resolution')
    os.environ.setdefault('W61_POOL', str(lease.POOL))
    os.environ['GIT_OPTIONAL_LOCKS'] = '0'
    rev, files = lease.provenance()
    check(approval.is_absolute() and approval.resolve() == approval and approval.is_file(), 'approval path')
    data = approval.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    permit = json.loads(data)
    rows = q.plan('learn')
    validate(permit, rev, rows)
    def snapshot():
        return inspect(q, rows, approval, rev, files, permit, sha)
    report = snapshot()
    if read_only:
        print(json.dumps(report))
        return
    check(report['ready'] and report['hold'], 'external HOLD and eligible handoff required')
    original_plan, original_sp = q.plan, q.sp
    def after_lock(line):
        # In cb4921852235 the first q.plan() is invoked only after LOCK_EX.
        # Use that point solely to acknowledge ownership and return the old plan.
        q.plan = original_plan
        check(line == 'learn' and owns_lock(os.getpid()), 'missing original queue lock')
        current = snapshot()
        check(current['ready'] and current['hold'] and q.sha(approval) == sha, 'handoff changed')
        current.update(manager_pid=os.getpid(), owns_lease_lock=True, acquired_at=q.now())
        q.put(approval.parent / 'fast_manager_state.json', current)
        print(json.dumps(current), flush=True)
        return original_plan(line)
    try:
        q.sp = Dispatch(original_sp, rows, approval, permit, sha)
        q.plan = after_lock
        q.main('learn')
    finally:
        q.plan, q.sp = original_plan, original_sp


def self_test():
    from tempfile import TemporaryDirectory
    from unittest.mock import Mock
    from p08.queue import plan
    rows = plan('learn')
    jobs = [j for j, r in rows.items() if fit(r)]
    check(len(rows) == 144 and len(jobs) == 32, 'fixture plan')
    with TemporaryDirectory() as tmp:
        a = Path(tmp).resolve() / 'approval.json'
        for mode in ('graph', 'vector', 'both'):
            peers = {} if mode == 'graph' else {j: jobs[i ^ 1] for i, j in enumerate(jobs)}
            permit = dict(base_rev=lease.REV, backend_rev='a'*40, mode=mode, gate='test',
                          allowed_jobs=jobs, peers=peers)
            validate(permit, 'a'*40, rows)
            raw = json.dumps(permit).encode()
            a.write_bytes(raw)
            proxy = Dispatch(Mock(), rows, a, permit, lease.digest(raw))
            for j,row in rows.items():
                initial = native(row)
                chosen = proxy.command(initial)
                if fit(row):
                    check(chosen == ['bash', LAUNCH, j, mode, *row['command'][-2:],
                                     peers.get(j,'none'),str(a)], 'delegated routing')
                else:
                    check(chosen is initial, 'unexpected routing')
            first = native(rows[jobs[0]])
            flag = a.parent / 'DISABLE'
            flag.touch()
            check(proxy.command(first) is first, 'disabled')
            flag.unlink()
            check(proxy.command(first) is first, 'disable must latch')
            proxy = Dispatch(Mock(), rows, a, permit, lease.digest(raw))
            a.write_bytes(raw+b' ')
            check(proxy.command(first) is first, 'approval changed')
            bad = dict(permit, allowed_jobs=[next(iter(rows))])
            try:
                validate(bad, 'a'*40, rows)
            except ValueError:
                pass
            else:
                raise AssertionError('phase zero accepted')
    print('PASS 3 modes x 144 rows. Only the 32 later fits are eligible. Disable and drift checked.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--self-test', action='store_true')
    parser.add_argument('approval', type=Path, nargs='?')
    args = parser.parse_args()
    if args.self_test:
        self_test()
    elif args.approval:
        manage(args.approval, args.check)
    else:
        parser.error('approval.json required')
