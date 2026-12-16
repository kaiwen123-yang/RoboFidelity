"""Capture the deterministic PPO minibatch without touching physics or Adam.

    with enabled() as report:
        rows = fast_vector.train_many(paths,rev,specs,graph=False)
    print(report.stats())

Only the pinned Python loss and backward run on the graph. Each policy owns its
own input, parameter, gradient and output buffers. Rollout collection, randperm,
gradient clipping, nonfinite checks, Adam and all scoring remain eager.
"""
from contextlib import contextmanager
import hashlib
import inspect
import textwrap
import time

PINS = {
    ('p07.gait', 'train'): '6aac9711bb463e7c231f8a4b812dbf5749fcbc481b97b3d2367c8324f19c26ca',
    ('p08.fast_vector', '_lane'): '82d5be40e51c43cb27f8a3ba506dc860a6223376320d5e5a545df667ed7a3bea',
}
BODY_SHA = 'b3a081653e5e12ff1db43aa3a99ac449befc1a812293edec7e6408d63979dc68'
WARMUP = 4
BATCH = 2048
PER_UPDATE = 32


def require(ok, reason):
    if not ok:
        raise RuntimeError('P08 PPO graph: '+reason)


class UpdateGraph:
    """Exactly one forward and backward per requested minibatch."""
    def __init__(self, backward, params, owner, *, cpu_fixture=False):
        import torch
        self.torch = torch
        self.backward = backward
        self.params = tuple(params)
        self.owner = owner
        self.cpu = cpu_fixture
        self.updates = self.calls = self.replays = 0
        self.capture_s = 0.
        self.graph = self.outputs = self.inputs = None
        self.ptrs = tuple(p.data_ptr() for p in self.params)
        self.grads = ()
        if not cpu_fixture:
            self.stream = torch.cuda.current_stream()
            self.record_stream = torch.cuda.Stream(device=self.stream.device)
            require(all(p.is_cuda and p.device==self.stream.device for p in self.params),
                    'single CUDA device required')
            require(self.stream.cuda_stream != 0, 'use a non-default training stream')
        else:
            require(not any(p.is_cuda for p in self.params),'CPU fixture only')

    def load(self, update, *inputs):
        torch = self.torch
        require(self.calls==self.updates*PER_UPDATE and update==self.updates+1,'step sequence')
        require(tuple(p.data_ptr() for p in self.params)==self.ptrs,'changed parameter storage')
        if self.graph is not None:
            require(tuple(p.grad.data_ptr() for p in self.params)==self.grads,'gradient replaced')
        if not self.cpu:
            require(torch.cuda.current_stream()==self.stream,'stream changed')
        if self.inputs is None:
            self.inputs = tuple(torch.empty_like(t) for t in inputs)
            self.ids = torch.empty(BATCH,device=inputs[0].device,dtype=torch.long)
        require(len(inputs)==len(self.inputs)==7,'rollout inputs')
        for x,dst in zip(inputs,self.inputs):
            require(not x.requires_grad and x.device==dst.device and x.dtype==dst.dtype
                    and x.shape==dst.shape and x.stride()==dst.stride(),'changed rollout layout')
            dst.copy_(x)
        self.updates += 1

    def __call__(self, ids):
        torch = self.torch
        require(ids.shape==self.ids.shape and ids.dtype==self.ids.dtype and ids.device==self.ids.device,
                'changed minibatch')
        self.ids.copy_(ids)
        if self.cpu:
            result = self.backward(*self.inputs,self.ids)
        elif self.calls<WARMUP:
            self.record_stream.wait_stream(self.stream)
            with torch.cuda.stream(self.record_stream):
                result = self.backward(*self.inputs,self.ids)
            self.stream.wait_stream(self.record_stream)
        else:
            require(torch.cuda.current_stream()==self.stream,'minibatch stream changed')
            if self.graph is None:
                # set_to_none in the frozen backward routine is executed once
                # during capture. Replays overwrite all gradient storage. Adam and
                # clip_grad_norm_ reuse it in place outside this graph.
                self.stream.synchronize()
                start = time.perf_counter()
                self.graph = torch.cuda.CUDAGraph()
                # MJWarp can supply a blocking external stream. Capturing there
                # collides with the legacy CUDA stream. Capture on a private
                # nonblocking PyTorch stream, then replay on the original stream.
                self.record_stream.wait_stream(self.stream)
                with torch.cuda.stream(self.record_stream):
                    self.graph.capture_begin()
                    try:
                        outputs = self.backward(*self.inputs,self.ids)
                        self.outputs = tuple(v.detach() for v in outputs)
                    finally:
                        self.graph.capture_end()
                self.stream.wait_stream(self.record_stream)
                self.grads = tuple(p.grad.data_ptr() for p in self.params)
                self.capture_s = time.perf_counter()-start
            self.graph.replay()
            self.replays += 1
            result = self.outputs
        self.calls += 1
        return result

    def stats(self):
        require(self.calls==self.updates*PER_UPDATE,'incomplete update')
        require(self.replays==(0 if self.cpu else max(0,self.calls-WARMUP)),'replay count')
        return dict(owner=self.owner,updates=self.updates,optimizer_steps=self.calls,
                    capture_count=int(self.graph is not None),replays=self.replays,
                    warmup=min(self.calls,WARMUP),capture_s=self.capture_s,
                    fixture=self.cpu,inputs_bytes=sum(v.numel()*v.element_size() for v in self.inputs)
                    if self.inputs is not None else 0)


def _make(fn, build):
    # Keep the entire source of the training loop, including every RNG call,
    # exactly pinned. Extract a local closure only from its common loss block.
    # An edited trainer is rejected rather than adapted by an approximate match.
    key=(fn.__module__,fn.__name__)
    source=inspect.getsource(fn)
    require(hashlib.sha256(source.encode()).hexdigest()==PINS.get(key),'unpinned trainer '+str(key))
    epoch="        for _ in range(cfg['epochs']):"
    i=source.index('                obs = x[ids]')
    j=source.index('                norm = nn.utils.clip_grad_norm_',i)
    body=source[i:j]
    require(hashlib.sha256(body.encode()).hexdigest()==BODY_SHA,'loss changed')
    args='x,a,lp,adv,values,done,labels'
    metrics='surrogate,vloss,symmetry,prediction_loss,penalty'
    setup=("        if update==1:\n"
           "            def _mb("+args+",ids):\n"+body+
           "                return "+metrics+"\n"
           "            _v2 = _build(_mb,params,out.name)\n"
           "        _v2.load(update,"+args+")\n")
    source=source[:i]+'                '+metrics+' = _v2(ids)\n'+source[j:]
    source=source.replace(epoch,setup+epoch,1)
    # Use a lexical factory so the training module receives no helper globals.
    block='def _install(_build):\n'+textwrap.indent(source,'    ')+'    return '+fn.__name__+'\n'
    local={}
    exec(compile(block,'<p08-v2-'+fn.__name__+'>','exec'),fn.__globals__,local)
    return local['_install'](build)


class Report:
    def __init__(self, cpu_fixture):
        self.items=[]
        self.cpu_fixture=cpu_fixture

    def build(self,backward,params,owner):
        item=UpdateGraph(backward,params,owner,cpu_fixture=self.cpu_fixture)
        self.items.append(item)
        return item

    def stats(self):
        lanes=[i.stats() for i in self.items]
        return dict(kind='ppo-minibatch-backward',loss_sha256=BODY_SHA,lanes=lanes,
                    optimizer_steps=sum(v['optimizer_steps'] for v in lanes),
                    capture_count=sum(v['capture_count'] for v in lanes),
                    replays=sum(v['replays'] for v in lanes))


@contextmanager
def enabled(active=True, *, cpu_fixture=False):
    """Process-local only. Enter after module reload. Physical graphs unchanged."""
    report=Report(cpu_fixture)
    if not active:
        yield report
        return
    from p07 import gait
    from p08 import fast_vector
    trainers=[(gait,'train'),(fast_vector,'_lane')]
    saved=[(m,name,getattr(m,name))for m,name in trainers]
    changed=[(m,name,_make(fn,report.build))for m,name,fn in saved]
    try:
        for m,name,fn in changed:
            setattr(m,name,fn)
        yield report
    finally:
        for m,name,fn in saved:
            setattr(m,name,fn)
