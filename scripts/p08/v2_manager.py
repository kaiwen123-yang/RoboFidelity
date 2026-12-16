"""P08 phase-1 extension of the original lease-aware manager.

Run as a script from the old checkout. Import the backend by absolute path
so the old p08.queue and training_plan keep their registered identities.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
if sys.path and Path(sys.path[0]).resolve() == HERE:
    del sys.path[0]

spec = importlib.util.spec_from_file_location('p08_v2_manager_base', HERE/'fast_manager.py')
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
lease, check = base.lease, base.check
GATE = 'P04-dev-P8-speed-check-02'
OUT = lease.BACKEND/'work/p04'
D = OUT/'P08-speed-v2'
APP = D/'approval.json'
J = lease.POOL/'jobs'
PROTOCOL = lease.BACKEND/'experiments/terrain_memory/p08/accel_v2.json'
REQUIRED = {'graph':{'optimizer','fixture','arithmetic','training','speed'},
            'vector':{'optimizer','physics','closed','sentinel','training','speed'}}


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as src:
        for b in iter(lambda:src.read(1024*1024), b''):
            h.update(b)
    return h.hexdigest()


def gate(rev):
    """Require the W61 terminal receipt and every listed output byte."""
    ticket = J/(GATE+'.json')
    issue = OUT/(GATE+'.issued')
    folder = OUT/GATE
    f = folder/'result.json'
    check(all(p.resolve()==p and p.is_file() for p in (ticket,issue,f)), 'gate path')
    t = read(ticket)
    check(t['job']==GATE and t['runtime']==str(lease.BACKEND) and
          t['state']=='ended' and t['exit_code']==0 and issue.read_text().strip()==rev,
          'gate lease')
    r = read(f)
    check(PROTOCOL.resolve()==PROTOCOL and PROTOCOL.is_file(), 'protocol path')
    raw = PROTOCOL.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    cfg = json.loads(raw)
    mode = r['mode']
    check(r['id']==GATE and r['source']==rev and r['status']=='qualified' and
          not r.get('blocked',False) and cfg.get('base_rev')==lease.REV and
          r.get('protocol_sha')==digest and mode in REQUIRED and
          isinstance(cfg.get('eligible'),list) and mode in cfg['eligible'], 'gate qualification')
    checks = r.get('checks')
    update_graph = r.get('update_graph',False)
    check(type(update_graph) is bool and (mode!='graph' or update_graph), 'invalid updater mode')
    flags = REQUIRED[mode]
    if mode=='vector' and update_graph:
        flags = flags | {'fixture','arithmetic','incremental'}
    check(isinstance(checks,dict) and flags<=checks.keys() and
          all(v is True for v in checks.values()), 'incomplete gate checks')
    files = r['files']
    actual = {}
    for p in folder.rglob('*'):
        check(p.resolve()==p and not p.is_symlink(), 'linked gate member')
        if p==f or p.is_dir():
            continue
        check(p.is_file(), 'non-file gate member')
        actual[p.relative_to(folder).as_posix()] = sha(p)
    check(actual and actual==files, 'gate member mismatch')
    return dict(job=GATE,ticket=sha(ticket),sha=sha(f),issue=sha(issue),
                mode=mode,update_graph=update_graph,protocol_sha=digest,checks=checks,files=actual)


def pairs(rows, allowed):
    """Pair neighbouring, still-new policies only within one original seed."""
    groups = {}
    for job,row in rows.items():
        if job in allowed and base.fit(row):
            groups.setdefault(row['command'][-1],[]).append(job)
    links = {}
    for jobs in groups.values():
        for a,b in zip(jobs[::2],jobs[1::2]):
            links[a] = b
            links[b] = a
    return links


def selection(rows,pending,mode):
    check(mode in REQUIRED, 'unsupported mode')
    pending = set(pending)
    if mode=='graph':
        return [k for k,row in rows.items() if k in pending and base.fit(row)], {}
    peers = pairs(rows,pending)
    return list(peers),peers


def inventory(rows,s,mode='vector'):
    check(len(rows)==144 and set(s['tasks'])==set(rows) and
          not s['active'] and not s['issues'] and not s.get('finished') and s['held'],
          'non-idle phase transition')
    done, pending = {}, []
    for job,row in rows.items():
        item = s['tasks'][job]
        if item['stage']=='done':
            done[job] = [item['lease'],item['result']]
        else:
            check(row['phase']==1 and item['stage']=='new','unresolved task '+job)
            pending.append(job)
    jobs,_ = selection(rows,pending,mode)
    check(jobs,'no eligible new training')
    return done,pending,jobs


def approval(rev,rows,s,proof):
    mode = proof['mode']
    done,pending,jobs = inventory(rows,s,mode)
    _,links = selection(rows,pending,mode)
    return dict(version=2,base_rev=lease.REV,backend_rev=rev,plan_sha256=lease.PLAN_SHA,
                gate=proof,mode=mode,allowed_jobs=jobs,peers=links,
                original_receipts=done,unissued=pending)


def inspect(q, rows, path, rev, files, permit, digest):
    # Keep every original identity, receipt and transition check. The v1
    # ready predicate requires all 128 later tasks to be new. Replace only
    # that predicate after verifying the precise closed/open partition.
    check(path==APP and path.resolve()==path and permit['version']==2 and
          permit['plan_sha256']==lease.PLAN_SHA and permit['mode'] in REQUIRED and
          permit['mode']==permit['gate']['mode'],'wrong phase-1 permit')
    check(permit['gate']==gate(rev), 'gate changed')
    approved = permit['unissued']
    old = permit['original_receipts']
    check(len(set(approved))==len(approved) and set(approved).isdisjoint(old)
          and set(approved).union(old)==set(rows)
          and all(rows[k]['phase']==1 for k in approved), 'invalid partition')
    jobs,links = selection(rows,approved,permit['mode'])
    check(jobs and links==permit['peers'] and jobs==permit['allowed_jobs'],
          'qualification selection changed')
    result = original_inspect(q, rows, path, rev, files, permit, digest)
    s = q.read(base.Q/'status.json')
    for k,binding in old.items():
        t = s['tasks'][k]
        check(t['stage']=='done' and [t['lease'],t['result']]==binding, 'historical receipt '+k)
    if not result['prior_handoff']:
        check(all(s['tasks'][k]['stage']=='new' for k in approved) and not s['active'],
              'intervening issue')
    result['ready'] = bool(result['phase0_done']==16 and not s['issues'] and not s.get('finished')
                           and result['hold'] and not result['disabled'])
    result['eligible_fits'] = len(jobs)
    result['mode'] = permit['mode']
    result['update_graph'] = permit['gate']['update_graph']
    result['base_done'] = len(old)
    return result


original_inspect = base.inspect


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    parser.add_argument('approval',type=Path)
    args=parser.parse_args()
    check(args.approval==APP and D.resolve()==D,'permit location')
    base.inspect=inspect
    try:
        base.manage(args.approval,args.check)
    finally:
        base.inspect=original_inspect


if __name__=='__main__':main()
