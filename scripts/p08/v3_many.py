"""P08 development backend. One physical batch with 1, 2, 4 or 8 independent PPO policies.

The graph boundaries exclude random samples, plant steps, resets, shuffles, norm
clipping and Adam. Per-policy tensor shapes, ordering and loss reductions are the
same as in fast_vector. A shared plant still needs its own MJWarp qualification.
"""
from contextlib import contextmanager, ExitStack
import hashlib
import inspect
from pathlib import Path
import sys
import os
import textwrap
import time
from unittest.mock import patch

from p07.common import check, put, sha
from p08 import fast_vector as v, v2_batch, v2_graph

WIDTHS = (1, 2, 4, 8)
EVIDENCE_PIN = 'd6bf39018b12b051c7938c7b488cf89ad6575bf351cc19f1e1987c6b793adfba'
DRIVER_PIN = '904a2462fcbc138eac66264f2434014b8b30150d603722b7d8603dcfb6ea9e6c'


def _digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def _readout_class():
    # Index lists would construct CUDA tensors from the host inside a graph.
    # Materialize the two index vectors once, with identical values and dtype.
    import torch
    src = inspect.getsource(v.Evidence.read)
    check(_digest(src) == EVIDENCE_PIN, 'contact supervision source changed')
    src = textwrap.dedent(src).replace('z[:,:,[0,1]]', 'z[:,:,self.front]').replace(
        'z[:,:,[3,2]]', 'z[:,:,self.rear]')
    ns = {}
    exec(compile(src, '<v3-evidence>', 'exec'), v.Evidence.read.__globals__, ns)

    class Recorded(v.Evidence):
        read = ns['read']

        def __init__(self,n,device):
            super().__init__(n,device)
            self.front = torch.tensor([0,1],device=device)
            self.rear = torch.tensor([3,2],device=device)
    return Recorded


class _Block:
    """One deterministic launch. First n arguments are copied at each call.
    The final arguments of the post block come from the paired pre graph.
    """
    def __init__(self,fn,n,owner,cpu):
        import torch
        self.fn,self.n,self.owner,self.cpu = fn,n,owner,cpu
        self.graph = None
        self.calls = self.replays = 0
        self.capture_s = 0.
        self.torch = torch
        if not cpu:
            self.stream = torch.cuda.current_stream()
            check(self.stream.cuda_stream != 0, 'non-default plant stream required')
            self.side = torch.cuda.Stream(device=self.stream.device)

    def __call__(self,*args):
        torch = self.torch
        check(not torch.is_grad_enabled(), 'rollout grad mode')
        self.calls += 1
        if self.calls <= v2_graph.WARMUP:
            return self.fn(*args)
        if self.calls == v2_graph.WARMUP+1:
            self.stage = tuple(torch.empty_like(x) for x in args[:self.n])
            self.fixed = args[self.n:]
        for src,dst in zip(args,self.stage):
            dst.copy_(src)
        if self.cpu:
            # Caller-owned snapshots must survive the next replay. CPU tests
            # overwrite the output buffers to exercise this lifetime as well.
            current = self.fn(*self.stage,*args[self.n:])
            if not self.n:
                return current
            if not hasattr(self,'outputs'):
                self.outputs = tuple(torch.empty_like(x) for x in current)
            for src,dst in zip(current,self.outputs):
                dst.copy_(src)
            return self.outputs
        check(self.stream==torch.cuda.current_stream(), 'rollout stream changed')
        check(all(x is y for x,y in zip(self.fixed,args[self.n:])), 'pre/post pointers changed')
        if self.graph is None:
            start=time.perf_counter()
            self.graph = torch.cuda.CUDAGraph()
            self.side.wait_stream(self.stream)
            with torch.cuda.stream(self.side):
                self.graph.capture_begin()
                try:
                    self.outputs = self.fn(*self.stage,*self.fixed)
                finally:
                    self.graph.capture_end()
            self.stream.wait_stream(self.side)
            self.capture_s = time.perf_counter()-start
        self.graph.replay()
        self.replays += 1
        return self.outputs

    def stats(self):
        check(self.replays==(0 if self.cpu else max(0,self.calls-v2_graph.WARMUP)),
              'rollout graph count')
        return dict(owner=self.owner,calls=self.calls,replays=self.replays,
                    capture_s=self.capture_s,captured=self.graph is not None)


class Report:
    def __init__(self,rollout_graph,update_graph,cpu):
        self.rollout_graph = rollout_graph
        self.update_graph = update_graph
        self.cpu = cpu
        self.blocks = []
        self.update = v2_graph.Report(cpu)

    def pair(self,pre,post,owner):
        pair = _Block(pre,0,owner,self.cpu),_Block(post,5,owner,self.cpu)
        self.blocks.extend(pair)
        return pair

    def stats(self):
        return dict(self.update.stats(),rollout_graph=self.rollout_graph,
                    update_graph=self.update_graph,cpu_fixture=self.cpu,
                    rollout_blocks=[x.stats() for x in self.blocks])


# Source sections are extracted only from the pinned trainer. Preserve every
# reward and PPO expression, including evaluation order and all audit fields.
_PRE = '''    def _pre():
        cmd = command(plan,clock)
        x = observe(cmd)
        return cmd,x,distribution(x)

    def _post(up,fall,bad,raw,a,cmd,x,pol):
        nonlocal reference
'''
_PACK = '''        # Pack same-dtype vectors along the leading dimension. Each
        # unbound row is contiguous and has the original local world order.
        scalars = torch.stack((pol.log_prob(raw).sum(1),critic(x).flatten(),reward,
                               boot,err,lateral.abs(),(yaw-heading).abs()))
        bits = torch.stack((terminal,done,timeout&~terminal&(horizon==600),
                            timeout&~terminal&(horizon<600),stopped,resuming,
                            cue>0,omega>0,omega<0))
        return previous_boot,lab,record,scalars,bits,swap,locked

    _before,_after = _report.pair(_pre,_post,out.name)
'''
_UNPACK = '''                previous_boot,lab,record,scalars,bits,swap,locked = _after(up,fall,bad,raw,a,cmd,x,pol)
                lp,old,reward,boot,err,lat,angle = scalars.clone().unbind(0)
                terminal,done,full,part,stopped,resuming,pulse,left,right = bits.clone().unbind(0)
                prior_done = done
                targets.append(lab.clone())
                records.append(record.clone())
                transitions.append((x.clone(),raw,lp,old,reward,terminal,done,boot,
                                    fall,bad,full,part,err,lat,angle,stopped,resuming,pulse,left,right,warn))
                capture('labels',lab)
                capture('swap',swap)
                capture('locked',locked)
'''


def _make_lane(report):
    src=inspect.getsource(v._lane)
    check(_digest(src)==v2_graph.PINS[('p08.fast_vector','_lane')],'unpinned lane')
    if report.rollout_graph:
        a=src.index('                terminal = fall|bad')
        b=src.index('                transitions.append',a)
        c=src.index("                capture('done'",b)
        post=src[a:b]
        clock=next(x for x in post.splitlines(True) if 'check(feedback_i' in x)
        post=''.join(x for x in post.splitlines(True) if not any(
            token in x for token in ('check(feedback_i','capture(','targets.append','prior_done =')))
        post=post.replace('records.append(torch.stack((quality,swap,supported,bonus,locked.float()),1))',
                          'record = torch.stack((quality,swap,supported,bonus,locked.float()),1)')
        src=src[:a]+clock+_UNPACK+src[c:]
        src=src.replace('                cmd = command(plan,clock)\n                x = observe(cmd)',
                        '                cmd,x,pol = _before()')
        src=src.replace('                pol = distribution(x)\n','')
        src=src.replace('    previous_boot = None',_PRE+textwrap.indent(
            textwrap.dedent(post),'        ')+_PACK+'    previous_boot = None',1)
    # Compute the ordered list once per nonempty mask. All schedule hashes
    # keep the original world ids and per-world episode serials.
    src=src.replace('                    restart(done)','                    restart(done.nonzero().flatten())')
    if report.update_graph:
        i=src.index('                obs = x[ids]')
        j=src.index('                norm = nn.utils.clip_grad_norm_',i)
        body=src[i:j]
        check(_digest(body)==v2_graph.BODY_SHA,'changed loss')
        args='x,a,lp,adv,values,done,labels'
        metrics='surrogate,vloss,symmetry,prediction_loss,penalty'
        setup=("        if update==1:\n"
               "            def _mb("+args+",ids):\n"+body+
               "                return "+metrics+"\n"
               "            _v2 = _report.update.build(_mb,params,out.name)\n"
               "        _v2.load(update,"+args+")\n")
        src=src[:i]+'                '+metrics+' = _v2(ids)\n'+src[j:]
        epoch="        for _ in range(cfg['epochs']):"
        src=src.replace(epoch,setup+epoch,1)
    ns=dict(v._lane.__globals__,_report=report)
    if report.rollout_graph:
        ns['Evidence']=_readout_class()
    exec(compile(src,'<p08-v3-lane>','exec'),ns)
    return ns['_lane']


def _coordinator():
    # Avoid four additional nonzero() host dependencies around reset. Check
    # equality on the complete qpos/qvel arrays, excluding only reset rows.
    src=inspect.getsource(v2_batch.run)
    a=src.index('                    q=sim.q[~mask]')
    b=src.index('            proposals=[lane.send(flag)',a)
    src=src[:a]+'''                    q=sim.q.clone()
                    vel=sim.v.clone()
                    sim.reset(mask)
                    same=(q==sim.q).all(1)&(vel==sim.v).all(1)
                    check(bool((same|mask).all()),'neighbor reset')
'''+src[b:]
    ns=dict(v2_batch.run.__globals__)
    exec(compile(src,'<p08-v3-batch>','exec'),ns)
    return ns['run']


def _validate(paths,specs,updates):
    check(len(paths)==len(specs) and len(paths) in WIDTHS, 'expected 1, 2, 4 or 8 lanes')
    check(len(set(p.resolve() for p in paths))==len(paths),'duplicate lane output')
    for p,s in zip(paths,specs):
        v._validate([p],[s],updates)


def _driver(report):
    src=inspect.getsource(v.train_many)
    check(_digest(src)==DRIVER_PIN,'unpinned training coordinator')
    ns=dict(v.train_many.__globals__,_validate=_validate,_run=_coordinator(),_lane=_make_lane(report),
            __file__=__file__)
    exec(compile(src,'<p08-v3-driver>','exec'),ns)
    return ns['train_many']


@contextmanager
def enabled(update_graph=True,*,rollout_graph=True,cpu_fixture=False):
    """Use only in one dedicated process. Restores any existing probe aliases."""
    report=Report(rollout_graph,update_graph,cpu_fixture)
    original=v.train_many
    driver=_driver(report)
    def call(paths,rev,specs,updates=512,*,graph=False,audit=False):
        if cpu_fixture:
            check(os.getenv('W61_SLOTS')=='local-unit-fixture' and
                  os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU fixture only')
        rows=driver(paths,rev,specs,updates,graph=graph,audit=audit)
        meta=dict(report.stats(),source=sha(Path(__file__)),trainer=sha(Path(v.__file__)),
                  batch=sha(Path(v2_batch.__file__)),minibatch=sha(Path(v2_graph.__file__)))
        for row,path in zip(rows,paths):
            f=Path(path)/'v3.json'
            put(f,meta)
            row['v3_record']=sha(f)
        return rows
    with ExitStack() as ctx:
        ctx.enter_context(patch.object(v,'train_many',call))
        probe=sys.modules.get('p08.fast_probe')
        if probe is not None and probe.train_many is original:
            ctx.enter_context(patch.object(probe,'train_many',call))
        yield report


def train_many(paths,rev,specs,updates=512,*,graph=False,audit=False,
               update_graph=True,rollout_graph=True,cpu_fixture=False):
    with enabled(update_graph,rollout_graph=rollout_graph,cpu_fixture=cpu_fixture):
        return v.train_many(paths,rev,specs,updates,graph=graph,audit=audit)
