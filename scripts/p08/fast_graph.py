"""P08 opt-in, coalesce the ten recorded 500 Hz cells of one 50 Hz action.

One ordinary action warms the original kernels. Capture records the identical
Warp/MJWarp calls and Trace copies without executing an extra action. Actor,
optimizer, reset, terminal and reward logic remain in their original locations.
Requires a fresh leased process. A capture or replay error must never retry
a possibly partially executed transition.
"""
from contextlib import contextmanager
import time


def require(ok, why):
    if not ok:
        raise RuntimeError('P08 action graph: '+why)


class _Inline:
    """Expand Plant's ten-step child graph during capture only.

    A graph containing conditional solver nodes cannot be launched recursively
    from a CUDA capture. Leave the original solver and its iteration gates intact.
    """
    def __init__(self, sim, wp):
        self.sim = sim
        self.wp = wp
        self.cells = 0

    def __getattr__(self, key):
        return getattr(self.wp,key)

    def capture_launch(self, graph):
        s = self.sim
        require(graph is s.graph, 'child graph mismatch')
        for _ in range(10):
            s.mw.step(s.model,s.data)
        self.cells += 1


class ActionGraph:
    def __init__(self, sim):
        import torch
        self.sim = sim
        self.trace = tr = sim.wp
        self.wp = tr.wp
        self.stream = self.wp.get_stream()
        self.torch = torch
        self.eager = tr.capture_launch
        require(tr.sim is sim and tr.i==0 and 'capture_launch' not in vars(tr),
                'install once after Trace and before stepping')
        require(tuple(tr.tr.shape)==(10,sim.n,4) and tuple(tr.xy.shape)==(10,sim.n,2)
                and tr.tr.is_cuda and tr.xy.is_cuda,'expected S7 training recorder')
        self.bound = self._pointers()
        self._check_stream()
        self.graph = None
        self.replays = 0
        self.capture_s = 0.
        self.first_replay_s = 0.
        self.calls = 0
        self.origin = None
        tr.capture_launch = self.dispatch

    def _pointers(self):
        s,t = self.sim,self.trace
        return tuple(x.data_ptr() for x in (s.q,s.v,s.u,s.wrench,s.warning,t.tr,t.xy,t.ft))

    def _check_stream(self):
        require(self.stream.cuda_stream!=0 and self.stream.cuda_stream==
                self.torch.cuda.current_stream().cuda_stream==self.wp.get_stream().cuda_stream,
                'Warp and torch must share the original non-default stream')

    def _capture(self):
        s,tr,wp = self.sim,self.trace,self.wp
        index = tr.i
        require(index==10 and self.graph is None, 'capture boundary')
        # Align the timer only once. Capture never reuses a torch allocation
        # for an intermediate: the only torch operations inside are copies
        # into the persistent, preallocated Trace storage.
        wp.synchronize_stream(self.stream)
        self.origin = s.data.time
        before = wp.to_torch(self.origin).clone()
        start = time.perf_counter()
        inline = _Inline(s,wp)
        tr.wp = inline
        try:
            with wp.ScopedCapture(stream=self.stream) as cap:
                for _ in range(10):
                    self.eager(s.graph)
            require(tr.i==index+10 and inline.cells==10,'incomplete graph')
        finally:
            tr.wp = wp
            tr.i = index     # Recording advanced only the Python trace cursor.
        require(self.torch.equal(before,wp.to_torch(s.data.time)),'capture advanced simulation')
        self.graph = cap.graph
        self.capture_s = time.perf_counter()-start
        return before

    def dispatch(self,graph):
        tr,s = self.trace,self.sim
        require(graph is s.graph and tr.i==self.calls,'feedback or graph drift')
        if self.calls<10:
            self.eager(graph)
        else:
            # Plant.step makes ten recorder calls per action. Launch exactly
            # once. The recorder surfaces are first read after all ten calls.
            if self.calls%10==0:
                self._check_stream()
                require(s.wp is tr and self.bound==self._pointers(),'recording storage changed')
                initial = self.graph is None
                if initial:
                    before = self._capture()
                    start = time.perf_counter()
                self.wp.capture_launch(self.graph,stream=self.stream)
                if initial:
                    # Replicate the simulator's single-precision time accumulation.
                    expected = before
                    for _ in range(100):
                        expected.add_(.0002)
                    require(self.torch.allclose(self.wp.to_torch(s.data.time),expected,
                                                atol=2.e-6,rtol=0.),'first action clock')
                    self.first_replay_s = time.perf_counter()-start
                self.replays += 1
            tr.i += 1
        self.calls += 1

    def stats(self):
        require(self.calls==self.trace.i and self.calls%10==0 and
                self.replays==max(0,self.calls//10-1),'incomplete action')
        return dict(kind='warp-100-recorded',worlds=self.sim.n,
                    native_actions=min(1,self.calls//10),replays=self.replays,
                    physics_substeps=self.calls*10,feedback_ticks=self.calls,
                    capture_s=self.capture_s,first_replay_s=self.first_replay_s,
                    capture_count=int(self.graph is not None),
                    outer_launches=min(10,self.calls)+self.replays)


def install(sim):
    """Install on an existing Plant+Trace before the first action (any nworld)."""
    return ActionGraph(sim)


class _Report:
    graph = None
    def stats(self):
        if self.graph is None:
            return dict(kind='native',replays=0,capture_count=0)
        return self.graph.stats()


@contextmanager
def enabled(active=True):
    """Scoped hook for the original single-worker p08.train.train path.

    Disable before constructing the plant to select the original implementation.
    Installation is process-local and supports exactly one learner per context.
    """
    report = _Report()
    if not active:
        yield report
        return
    from p07 import gait
    original = gait.Trace
    def make(sim):
        require(report.graph is None,'one plant per learner context')
        sim.wp = original(sim)
        report.graph = install(sim)
        return sim.wp
    gait.Trace = make
    try:
        yield report
    finally:
        gait.Trace = original
