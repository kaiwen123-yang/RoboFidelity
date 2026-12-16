"""D57 inventory and P01 verifiable storage retirement. No H: writes or GPU process control.

Only the four settled 079d3e18ee6d producers may use this retirement adapter.
Other releases remain inventoried but protected. No network writes except explicit upload.
"""
import argparse
from collections import Counter
from contextlib import contextmanager, ExitStack
from datetime import datetime, timedelta, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import io
import tempfile
import tarfile
import stat
import subprocess as sp
import sys

ROOT = Path(__file__).resolve().parents[2]
BASE = Path('/root/autodl-tmp')
REPO = 'kaiwen123-yang/MCP-RL'
SOURCE = '079d3e18ee6d42ec64aa10de58b9f15acb38ab04'
TAG = 'p01-dev-' + SOURCE[:12]
URL = f'https://github.com/{REPO}/releases/'
PROOFS = ROOT / 'results/terrain_memory/p01' / SOURCE[:12]
WORK = ROOT / 'work/p02x'
LEDGER = WORK / 'storage'
JOBS = tuple('p01-v1-m'+s+'-A' for s in ('630801-s63091','630801-s63092','630802-s63091','630803-s63092'))
PUBLIC = {'.json','.jsonl','.log','.csv','.xml','.npz','.mp4','.bin','.mjb'}
LIMIT = 256*1024**2
H64 = re.compile('[a-f0-9]{64}')
GH = '/usr/local/bin/gh'
POOL = BASE/'MCP-RL-w61-joint/work/w61/pool'
RUNTIME = BASE/'MCP-RL-p01-runtime'
PINS = dict(zip(JOBS,(
    '565db3372d9fef1221dca81ea719e1ee9f5eaeb214d9ed6a3289c67448074461',
    'c74bbe5e2b8e65eea7f55d8423d42d107af38bd0fa18c1e8713d98b84a8c839c',
    'e3f4200f4fdff198251a32bb8ea654b9f817edc2527f560ace5cab4664e3d142',
    '0e0da2fa7eabdbb7b87f18f8db3a431cccd1c377f013fc495ddece49e248e19b')))
KEYS = ('name','id','browser_download_url','digest','size')


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True).encode()+b'\n'


def save(path, data):
    check(path.parent.resolve()==path.parent, "linked ledger")
    path.parent.mkdir(parents=True, exist_ok=True)
    check(path.parent.resolve(strict=True)==path.parent, 'linked ledger directory')
    tmp = path.with_suffix('.'+str(os.getpid())+'.pending')
    with tmp.open('xb') as f:
        os.fchmod(f.fileno(),0o600)
        f.write(encode(data))
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def read(path, expected=None):
    check(path.resolve(strict=True)==path and path.is_file() and path.stat().st_size<128*2**20,'unsafe receipt')
    b = path.read_bytes()
    check(expected is None or sha(b)==expected,'receipt digest mismatch')
    return json.loads(b)


def run(cmd, cwd=None):
    p = sp.run(cmd,cwd=cwd,stdout=sp.PIPE,stderr=sp.PIPE,env=dict(os.environ, GH_HOST='github.com',
               GIT_TERMINAL_PROMPT='0', GH_PROMPT_DISABLED='1'))
    if p.returncode:
        raise RuntimeError('failed '+cmd[0].split('/')[-1])
    return p.stdout.decode().strip()


def project(root):
    check(root.parent==BASE and re.fullmatch(r'MCP-RL(?:-[A-Za-z0-9_.-]+)?',root.name)
          and root.resolve(strict=True)==root,'not a D57 project worktree')
    url = run(['git','remote','get-url','origin'],root).removesuffix('/').removesuffix('.git')
    check(url in [k+REPO for k in ('https://github.com/','git@github.com:','ssh://git@github.com/',
                                   'ssh://git@github.com:22/','ssh://git@ssh.github.com:443/')],'foreign repository')
    check(Path(run(['git','rev-parse','--show-toplevel'],root))==root,'wrong root')


def remote():
    # An absent, private, incomplete or drifting release never authorizes a deletion.
    data = json.loads(run([GH,'api',f'repos/{REPO}/releases/tags/{TAG}']))
    check(data['html_url']==URL+'tag/'+TAG and data['tag_name']==TAG and not data['draft'],'wrong release')
    check(json.loads(run([GH,'api',f'repos/{REPO}/commits/{TAG}']))['sha']==SOURCE,'tag moved')
    items = data['assets']
    check(len(set(a['name'] for a in items))==len(items),'duplicate volume name')
    return {a['name']:a for a in items}


def rootscan(root):
    buckets = Counter()
    seen, large, assets = set(), [], {}
    count, errors, links = 0, 0, 0
    def visit(folder):
        nonlocal count, errors, links
        try:
            with os.scandir(folder) as it:
                for e in it:
                    try:
                        if e.is_symlink():
                            links += 1
                            continue
                        if e.is_dir(follow_symlinks=False):
                            visit(Path(e.path))
                            continue
                        if not e.is_file(follow_symlinks=False):
                            continue
                        s = e.stat(follow_symlinks=False)
                        p = Path(e.path)
                        rel = p.relative_to(root)
                        parts = rel.parts
                        count += 1
                        if s.st_size>100_000_000:
                            large.append(dict(path=rel.as_posix(),bytes=s.st_size,nlink=s.st_nlink))
                        key = (s.st_dev,s.st_ino)
                        if s.st_nlink>1:
                            if key in seen:
                                continue
                            seen.add(key)
                        k = 1 if parts[0]!='work' else 2
                        if 'jobs' in parts[:4]:
                            k = parts.index('jobs')+2
                        buckets['/'.join(parts[:k])] += s.st_blocks*512
                        if (e.name.endswith(('.ack.json','.remote.json')) or e.name=='complete.json') \
                                and parts[0]=='work' and s.st_size<2**22:
                            try:
                                row = read(p)
                                for a in row.get('assets',[row]):
                                    if isinstance(a,dict) and str(a.get('browser_download_url','')).startswith(URL+'download/'):
                                        assets[a['id']] = {k:a[k] for k in KEYS}
                            except (ValueError,KeyError,TypeError,AttributeError):
                                pass
                    except OSError:
                        errors += 1
        except OSError:
            errors += 1
    visit(root)
    return dict(files=count,skipped_links=links,scan_errors=errors,allocated_bytes=sum(buckets.values()),
                allocated_by_directory=buckets,large=large,local_asset_metadata=list(assets.values()))


def release_indexes():
    """Published index hints for reconciliation only. Never feed these into retire()."""
    directory = ROOT/'results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12'
    result = {}
    for version in ('w61','w63'):
        section = directory/version
        indexes, skipped, assets = [], [], {}
        def inspect(value):
            if isinstance(value,list):
                for item in value:
                    inspect(item)
            elif isinstance(value,dict):
                if set(KEYS)<=value.keys() and str(value['browser_download_url']).startswith(URL+'download/'):
                    assets[str(value['id'])] = {k:value[k] for k in KEYS}
                else:
                    for item in value.values():
                        inspect(item)
        for p in sorted(section.rglob('*.json')):
            if not any(k in p.name for k in ('index','publish','asset','release','delivery')):
                continue
            key = p.relative_to(section).as_posix()
            try:
                inspect(read(p))
                indexes.append(key)
            except (OSError,ValueError,RecursionError):
                skipped.append(key)
        result[version] = dict(paths=indexes,unreadable=skipped,missing=not section.is_dir(),assets=list(assets.values()))
    return result


def inventory():
    rows = {}
    for root in sorted(BASE.glob('MCP-RL*')):
        try:
            project(root)
            rows[root.name] = rootscan(root)
        except (ValueError,RuntimeError,OSError):
            rows[root.name] = dict(skipped=True)
    gpu = {}
    for k,q in [('gpu','index,uuid,memory.total,memory.free'),('compute-apps','gpu_uuid,pid,used_memory')]:
        try:
            gpu[k] = run(['nvidia-smi','--query-'+k+'='+q,'--format=csv,noheader,nounits']).splitlines()
        except (RuntimeError,OSError):
            gpu[k] = None
    return dict(at=now(),roots=rows,devices=gpu,processes_terminated=0,release_indexes=release_indexes(),
                scope='read only; asset metadata from local receipts, no automatic W61/W63 deletion')


def kind(group, fn):
    if group.startswith('video-'):
        return 'movies' if re.fullmatch(r'(fresh|loaded)-[013]\.mp4',fn) else None
    if re.fullmatch(r'(fresh|loaded)-[013]/((material|actuation)-[0-9]+|w55-f/(control|drift|w62-horizons)-[0-9]+)\.npz',fn):
        return 'signals'
    return None


def consumers(path):
    policy = read(path)
    check(policy.get('registry_complete') is True and type(policy.get('keep')) is list,'consumer registry not closed')
    check(set(policy)<={'registry_complete','keep','movies','signals'},'unknown consumer field')
    for p in policy['keep']:
        check(p and not p.startswith('/') and '..' not in Path(p).parts and Path(p).as_posix()==p,'invalid keep prefix')
    allowed = set()
    for k in ('movies','signals'):
        if k not in policy:
            continue
        required = policy[k]
        check(type(required) is list and (k=='movies' or 'L3_extraction' in required),'load/trajectory consumer missing')
        if required:
            check(all(isinstance(n,str) and re.fullmatch('[a-zA-Z0-9_-]+',n) for n in required),'bad consumer id')
            if not (WORK/'state.json').is_file():
                continue
            snapshot = read(WORK/'state.json')
            state = snapshot['tasks']
            if not all(state.get(n,{}).get('state')=='done' and
                       H64.fullmatch(state[n].get('sha256') or '') for n in required):
                continue
            graph = read(WORK/'graph.json')
            check(graph['hash']==snapshot['hash'] and all(n in graph['tasks'] for n in required)
                  and graph['sha']==run(['git','rev-parse','HEAD'],ROOT),'foreign consumer graph')
            for n in required:
                receipt = read(WORK/(n+'.json'),state[n]['sha256'])
                check(receipt.get('ok') is True,'consumer output not accepted')
                if n=='L3_extraction':
                    check(receipt['source_files']==88 and receipt['samples']==220000
                          and receipt['sha256']==fingerprint(WORK/'rr5k.npz')['sha256'],'compact trace missing or changed')
        allowed.add(k)
    return policy, allowed


def enabled(group, fn, rules):
    policy, allowed = rules
    entry = Path(group)/fn
    if any(entry==Path(x) or Path(x) in entry.parents for x in policy['keep']):
        return False
    return kind(group,fn) in allowed


def live_check(assets, current):
    for a in assets:
        name = a['name']
        b = current.get(name,{})
        check(b.get('state')=='uploaded' and a['size']>0 and all(a[k]==b.get(k) for k in KEYS)
              and a['browser_download_url']==URL+'download/'+TAG+'/'+name
              and re.fullmatch('sha256:[0-9a-f]{64}',a['digest']),'asset drift')


def volume_map(group, files, assets):
    # Reproduce W63 volumes() offsets, not the TARs. The frozen source inventory and
    # the producer's byte-for-byte reconstruction bind the member bytes to the release.
    offset_map = {}
    i,used = 1,0
    consumed = set()
    for name in sorted(files):
        entry = files[name]
        n = entry['bytes']
        check(n>=0,'negative length')
        extents = []
        for offset in range(0,max(1,n),LIMIT):
            size = min(n-offset,LIMIT)
            if used+size>LIMIT:
                i += 1
                used = 0
            asset = f'{group}-{SOURCE[:12]}-p{i:04d}.tar'
            check(asset in assets,'missing volume')
            consumed.add(asset)
            member = 'job/'+name+('.offset-'+str(offset) if n>LIMIT else '')
            extents.append(dict(asset=asset,member=member,offset=offset,bytes=size))
            used += size
        check(sum(d['bytes'] for d in extents)==n,'incomplete extents')
        offset_map[name] = extents
    expected = {k for k in assets if k.startswith(group+'-')}
    check(consumed==expected,'wrong volume count')
    return offset_map


def safe_stat(s):
    check(stat.S_ISREG(s.st_mode) and s.st_nlink==1,'nonordinary/linked file')
    return [s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns]


def file_sha(f):
    h = hashlib.sha256()
    while data := f.read(2**20):
        h.update(data)
    return h.hexdigest()


def fingerprint(path):
    check(path.resolve(strict=True)==path,'linked source')
    before = safe_stat(path.stat(follow_symlinks=False))
    with path.open('rb') as f:
        digest = file_sha(f)
        check(before==safe_stat(os.fstat(f.fileno())),'source changed during read')
    return dict(bytes=before[2],sha256=digest,identity=before)


def originals(root, group, expected):
    # Exact index order from scripts/p01/delivery.py:inventory.
    check(H64.fullmatch(expected['sha256']),'source SHA format')
    path = root/'work/w63/jobs'/group
    check(path.resolve(strict=True)==path,'linked job root')
    cache = LEDGER/'source'/(group+'-'+expected['sha256']+'.json')
    if cache.exists():
        files = read(cache)
    else:
        files = {}
        for p in sorted(path.rglob('*')):
            check(not p.is_symlink(),'linked job member')
            if p.is_file() and p.suffix.lower() in PUBLIC:
                files[p.relative_to(path).as_posix()] = fingerprint(p)
    h = hashlib.sha256()
    for name in sorted(files,key=Path):
        check(not name.startswith('/') and '..' not in Path(name).parts and Path(name).as_posix()==name, 'bad member')
        row = files[name]
        check(row['bytes']==row['identity'][2] and H64.fullmatch(row['sha256']),'input metadata')
        h.update(name.encode()+b'\0'+bytes.fromhex(row['sha256']))
    check(h.hexdigest()==expected['sha256'],'source tree differs from verified P01 release')
    if not cache.exists():
        save(cache,files)
    return files


def releases():
    proof, assets = {}, {}
    for job in JOBS:
        matches = list(PROOFS.glob('ship-'+job+'-*.json'))
        check(len(matches)==1,'missing or competing P01 release proofs')
        doc = read(matches[0],PINS[job])
        q = doc['result']
        check(doc['kind']=='release' and doc['task']=='ship-'+job and doc['source']==SOURCE
              and doc['input_sha256']==q['delivery_sha256'] and q['source_commit']==SOURCE
              and q['job']==job and q['ok'] is True and q['release']==URL+'tag/'+TAG,'publication binding')
        check(q['bytes']==sum(a['size'] for a in q['assets'])
              and q['reconstruction']['volumes']==len(q['assets']),'size or volume count')
        proof[job] = q
        for a in q['assets']:
            check(a['name'] not in assets and re.fullmatch(
                '(video-)?'+re.escape(job)+'-'+SOURCE[:12]+r'-p[0-9]{4}\.tar',a['name']),'asset identity')
            assets[a['name']] = a
    return proof, assets


def source_files(root, proof, assets):
    state = read(root/'work/p01/d57/state.json')
    check(state['source']==SOURCE and all(state['tasks'][t]['state']=='done'
          for t in (*JOBS,*('ship-'+job for job in JOBS),'aggregate')),'open P01 job or release')
    groups = {}
    for job, q in proof.items():
        d = read(root/'work/p01/delivery'/(job+'.remote.json'),q['delivery_sha256'])
        r = read(root/'work/w63/jobs'/job/'receipt.json',q['receipt_sha256'])
        check(r['job']==job and r['source_commit']==SOURCE and r['finished'] and r['status'],'open producer')
        check(all(d[k]==q[k] for k in ('ok','job','source_commit','release','bytes','receipt_sha256','reconstruction'))
              and set(d['inputs'])=={job,'video-'+job}
              and [{k:a[k] for k in KEYS} for a in d['assets']]==q['assets'],'local delivery drift')
        n = 0
        for group, expected in d['inputs'].items():
            files = originals(root,group,expected)
            offsets = volume_map(group,files,assets)
            groups[group] = {fn:dict(data,extents=offsets[fn]) for fn,data in files.items()}
            n += len(files)
        check(q['reconstruction']['files']==n,'coverage count')
    return groups


def quiet():
    check(os.environ.get('W61_POOL',str(POOL))==str(POOL) and (POOL/'capacity.json').is_file()
          and (POOL/'jobs').is_dir() and POOL.resolve()==POOL,'unknown W61 lease pool')
    for pattern in ('p01-*.json','w63-render-p01-*.json'):
        for p in (POOL/'jobs').glob(pattern):
            check(read(p).get('state')=='ended','P01 lease pending or live')


@contextmanager
def locked(paths):
    with ExitStack() as stack:
        for p in paths:
            check(p.resolve()==p,'linked lock')
            f = stack.enter_context(p.open('ab'))
            safe_stat(os.fstat(f.fileno()))
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield


def replacement(a):
    return LEDGER/'restored'/(a['name']+'.json')


def certify(assets,current,allow_missing=False):
    verified = {}
    for name, a in assets.items():
        if name not in current and allow_missing:
            continue
        if name in current and a['id']!=current[name]['id']:
            record = read(replacement(a))
            check(record['original']==a,'unexpected replacement')
            a = dict(a,id=record['new_id'])
        live_check([a],current)
        verified[name] = a
    return verified


def restore_one(root, groups, a):
    """Recreate ONE absent, already public volume from verified members. Never replace a remote file."""
    name = a['name']
    group = name.split('-'+SOURCE[:12]+'-p')[0]
    members = []
    check(os.environ.get('W62_EFFECTIVE_EGRESS')=='autodl-academic','official egress required')
    with tempfile.TemporaryDirectory(dir=LEDGER) as tmp:
        path = Path(tmp)/name
        with tarfile.open(path,'w') as tar:
            for fn, f in sorted(groups[group].items()):
                for part in f['extents']:
                    if part['asset']!=name:
                        continue
                    local = root/'work/w63/jobs'/group/fn
                    check(fingerprint(local)['sha256']==f['sha256'],'changed source for restoration')
                    info = tarfile.TarInfo(part['member'])
                    info.size = part['bytes']
                    with local.open('rb') as stream:
                        stream.seek(part['offset'])
                        tar.addfile(info,stream)
                    members.append(dict(member=part['member'],source='job/'+fn,offset=part['offset'],
                                        bytes=part['bytes'],original_bytes=f['bytes']))
            blob = json.dumps(dict(job=group,source_commit=SOURCE,members=members),ensure_ascii=False).encode()
            info = tarfile.TarInfo('W63-members.json')
            info.size = len(blob)
            tar.addfile(info,io.BytesIO(blob))
        check(members and a['size']==path.stat().st_size and 'sha256:'+fingerprint(path)['sha256']==a['digest'],
              'recreated volume does not match published SHA and size')
        check(name not in remote(),'volume appeared before upload')
        try:
            run([GH,'release','upload',TAG,str(path),'--repo',REPO])
        except RuntimeError:
            pass  # Lost response? Never POST twice, verify what actually exists.
        live = remote()
        check(name in live,'upload failed or not yet visible')
        new = dict(a,id=live[name]['id'])
        live_check([new],live)
        save(replacement(a),dict(at=now(),original=a,new_id=new['id']))


def proposal(root,groups,assets,rules):
    selected = []
    for group, files in sorted(groups.items()):
        for name, row in sorted(files.items()):
            if not enabled(group,name,rules):
                continue
            path = root/'work/w63/jobs'/group/name
            check(not path.is_symlink(),'linked file')
            if not path.exists():
                continue
            check(path.resolve(strict=True)==path and safe_stat(path.lstat())==row['identity'],'source inode drift')
            selected.append(dict(group=group,name=name,**row))
    return dict(root=str(root),policy=rules[0],eligible=sorted(rules[1]),assets=assets,
                selected=selected,bytes=sum(r['bytes'] for r in selected))


@contextmanager
def pinned(root, row):
    path = root/'work/w63/jobs'/row['group']/row['name']
    check(path.resolve(strict=True)==path and kind(row['group'],row['name']),'unsafe candidate')
    with ExitStack() as stack:
        d = os.open(root,os.O_DIRECTORY|os.O_NOFOLLOW|os.O_RDONLY)
        stack.callback(os.close,d)
        dev = os.fstat(d).st_dev
        for piece in path.relative_to(root).parts[:-1]:
            d = os.open(piece,os.O_DIRECTORY|os.O_NOFOLLOW|os.O_RDONLY,dir_fd=d)
            stack.callback(os.close,d)
            check(os.fstat(d).st_dev==dev,'nested filesystem')
        handle = stack.enter_context(os.fdopen(os.open(path.name,os.O_NOFOLLOW|os.O_RDONLY|os.O_NONBLOCK,dir_fd=d),'rb'))
        s = os.fstat(handle.fileno())
        check(safe_stat(s)==row['identity'] and s.st_dev==dev and file_sha(handle)==row['sha256'],'changed source file')
        yield path, d, s.st_blocks*512


def unoccupied(paths):
    p = sp.run(['lsof','-nP','-t','--',*map(str,paths)],capture_output=True)
    # Matching our open files is a positive control. Missing lsof / no matches / stderr all veto.
    check(p.returncode==0 and not p.stderr and set(p.stdout.split())=={str(os.getpid()).encode()},
          'lsof inconclusive or another process is using a file')


def append(path, row):
    check(path.resolve()==path,'linked audit log')
    with path.open('ab') as f:
        safe_stat(os.fstat(f.fileno()))
        f.write(encode(row))
        f.flush()
        os.fsync(f.fileno())


def retire(root, plan, policy):
    entries = plan['selected']
    digest = sha(encode(plan))
    audit = LEDGER/'retirement.jsonl'
    total = logical = count = 0
    for i in range(0,len(entries),32):
        batch = entries[i:i+32]
        with ExitStack() as stack:
            targets = [stack.enter_context(pinned(root,r)) for r in batch]
            rules = consumers(policy)
            check(rules[0]==plan['policy'] and set(plan['eligible'])<=rules[1],'consumers changed')
            check(all(enabled(r['group'],r['name'],rules) for r in batch),'consumer active')
            quiet()
            unoccupied([t[0] for t in targets])
            for row,(path,d,blocks) in zip(batch,targets):
                details = dict(at=now(),plan_sha256=digest,path=str(path),bytes=row['bytes'],sha256=row['sha256'],
                               extents=row['extents'],remote=[plan['assets'][k] for k in sorted(
                                   {x['asset'] for x in row['extents']})])
                append(audit,dict(details,event='intent'))
                check(safe_stat(os.stat(path.name,dir_fd=d,follow_symlinks=False))==row['identity']
                      and safe_stat(path.lstat())==row['identity'],'source changed before unlink')
                os.unlink(path.name,dir_fd=d)
                os.fsync(d)
                append(audit,dict(details,event='unlinked',removed_allocated_bytes=blocks))
                count += 1
                total += blocks
                logical += row['bytes']
    return dict(at=now(),plan_sha256=digest,unlinked=count,removed_allocated_bytes=total,logical_bytes=logical,
                audit=str(audit) if count else None)


def execute(command, root, policy):
    proof, assets = releases()
    if command=='inventory':
        report = inventory()
        report['frozen_p01_assets'] = list(assets.values())
        path = LEDGER/'inventory.json'
        save(path,report)
        return dict(report=str(path),worktrees=list(report['roots']),devices=report['devices'],
                    receipt_volumes=len(assets),receipt_bytes=sum(a['size'] for a in assets.values()))
    check(root==RUNTIME and ROOT!=root,'P01 runtime path')
    project(root)
    check(run(['git','rev-parse','HEAD'],root)==SOURCE,'P01 source')
    base = root/'work/p01'
    paths = [base/'d57/lock',*(base/'delivery'/(j+'.lock') for j in JOBS),base/'delivery/publish.lock']
    with locked(paths):
        quiet()
        current = remote()
        live = certify(assets,current,allow_missing=command=='upload')
        if command=='upload':
            missing = sorted(set(assets)-set(live))
            if missing:
                groups = source_files(root,proof,assets)
                for name in missing:
                    restore_one(root,groups,assets[name])
                live = certify(assets,remote())
            return dict(verified=len(live),restored=missing,local_files_removed=0)
        check(policy==WORK/'consumers.json','consumer registry must be work/p02x/consumers.json')
        rules = consumers(policy)
        groups = source_files(root,proof,assets)
        path = LEDGER/'plan.json'
        if command=='apply':
            previous = read(path)
            # L3 can finish between the movie plan and apply. Never admit new
            # candidates without a new dry-run, even when a gate just opened.
            check(set(previous['eligible'])<=rules[1],'previously eligible consumer now blocked')
            rules = (rules[0],set(previous['eligible']))
        plan = proposal(root,groups,live,rules)
        digest = sha(encode(plan))
        if command=='plan':
            save(path,plan)
            save(LEDGER/'plans'/(digest+'.json'),plan)
            return dict(plan=str(path),sha256=digest,candidates=len(plan['selected']),eligible=plan['eligible'],
                        bytes=plan['bytes'],unlinked=0,verified=len(live))
        check(command=='apply' and read(path)==plan and read(LEDGER/'plans'/(digest+'.json'),digest)==plan,
              'dry-run required or candidate set changed; re-plan')
        check(os.geteuid()==0,'root visibility needed for lsof on D57')
        # Fresh metadata after the local scan. Producer and publish locks remain held.
        check(certify(assets,remote())==live,'release changed after dry-run')
        result = retire(root,plan,policy)
        save(LEDGER/'last-apply.json',result)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('inventory','upload','plan','apply'))
    parser.add_argument('--runtime',type=Path,default=RUNTIME)
    parser.add_argument('--consumers',type=Path,default=WORK/'consumers.json')
    args = parser.parse_args()
    project(ROOT)
    check(LEDGER.resolve()==LEDGER,'linked work directory')
    LEDGER.mkdir(exist_ok=True,parents=True)
    with locked([LEDGER/'lock']):
        result = execute(args.command,args.runtime.absolute(),args.consumers.absolute())
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':
    main()
