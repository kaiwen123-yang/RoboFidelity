"""Same private requests, four execution routes, full per-world output verification."""
from __future__ import annotations

import ctypes as ct
import hashlib
import statistics
import time

import numpy as np
import torch as t

from tools.rf_pool import check

FIELDS = ("q", "v", "warm", "velocity", "position", "force", "clearance", "newton")
INPUT = ("q", "v", "warm", "ctrl", "down")


def masks(n, history):
    check(n % 512 == 0 and n > 0, "whole policies")
    a = np.arange(n)
    past = np.unpackbits(np.frombuffer(history, dtype=np.uint8)).reshape(-1, 8, 512)
    # Take an early and a late slice, concatenate real 8-policy decisions for larger widths.
    result = {"stride": a % 4 == 0, "cluster": a % 512 < 128}
    for k, start in (("early", 0), ("late", len(past)-n//4096)):
        result[k] = past[start:start+n//4096].reshape(-1).astype(bool)
    for v in result.values():
        check(len(v) == n and (v.reshape(-1, 512).sum(1) == 128).all(), "private budget")
    return result


def permute(mask):
    return np.r_[np.flatnonzero(mask), np.flatnonzero(~mask)].astype(np.int32)


def signature(x):
    return hashlib.sha256(x.detach().contiguous().cpu().numpy().tobytes()).hexdigest()


def difference(expected, actual):
    for k, x, y in zip(FIELDS, expected, actual, strict=True):
        check(x.shape == y.shape and x.dtype == y.dtype, "shape or precision")
        a, b = [v.contiguous().view(t.uint8) for v in (x, y)]
        if not t.equal(a, b):
            u = int((a.flatten()!=b.flatten()).nonzero()[0].item())//x.element_size()
            i = tuple(int(z) for z in np.unravel_index(u, x.shape))
            return dict(field=k, index=i, world=i[1 if k in ("force","position","velocity") else 0],
                        expected=x[i].item(), actual=y[i].item(),
                        max_abs=(x.double()-y.double()).abs().max().item())
    return None


def pointers(xs):
    return [ct.c_void_p(v.data_ptr()) for v in xs]


def stream():
    return ct.c_void_p(t.cuda.current_stream().cuda_stream)


def outputs(n):
    return [t.empty(shape, device="cuda", dtype=t.float32) for shape in
            ((10,n,2),(10,n,2),(10,n,4),(n,))] + [t.empty(n, device="cuda", dtype=t.int32)]


class Bench:
    def __init__(self, lib, source, n):
        self.lib, self.n = ct.CDLL(str(lib)), n
        with np.load(source, allow_pickle=False) as z:
            state = {k: t.as_tensor(z[k][np.arange(n)%len(z["q"])], dtype=t.float32, device="cuda")
                     for k in INPUT}
            self.orig = list(state.values())
            m, link = np.ascontiguousarray(z["model"]), np.ascontiguousarray(z["link"])
        check(m.dtype == np.float64 and link.dtype == np.int32, "native model")
        err = ct.c_int()
        self.lib.go2_gpu_model.restype = ct.c_void_p
        self.model = ct.c_void_p(self.lib.go2_gpu_model(ct.c_void_p(m.ctypes.data), ct.c_void_p(link.ctypes.data),
                                                       len(link), ct.byref(err)))
        check(self.model.value and not err.value, "CUDA model")
        self.order = t.empty(n, dtype=t.int32, device="cuda")
        self.bad = t.empty(n//512, dtype=t.int32, device="cuda")
        self.x = [t.empty_like(v) for v in self.orig]
        self.out = outputs(n)
        self.buffers = []
        for size in (n//4, 3*n//4):
            self.buffers.append(([t.empty_like(v[:size]) for v in self.x], outputs(size), t.cuda.Stream()))

    def launch(self, sub, x, out, indexed=False):
        args = pointers([sub,*x,*out])
        if indexed:
            code = self.lib.rf_routed(self.model,len(sub),*pointers([self.order]),*args,stream())
        else:
            code = self.lib.go2_gpu_action(self.model,len(sub),30,ct.c_float(1e-8),ct.c_float(1e-3),
                                          *args,stream())
        check(not code, f"launch error {code}")

    def run(self, mode, sub, high, timed=False):
        for x, src in zip(self.x, self.orig):
            x.copy_(src)
        if timed:
            t.cuda.synchronize()
            marks = [t.cuda.Event(enable_timing=True) for _ in range(4)]
            for e in marks:
                e.record()
            t.cuda.synchronize()
            begin = time.perf_counter()
            marks[0].record()
        split = mode in ("serial", "dual")
        if mode != "original":
            code = self.lib.rf_partition(self.n, *pointers([sub]), high,
                                         *pointers([self.order,self.bad]), stream())
            check(not code, "partition failed")
        if split:
            indices = self.order.long().split((self.n//4,3*self.n//4))
            requests = []
            for ids,(x,_,_) in zip(indices,self.buffers,strict=True):
                requests.append(sub.index_select(0,ids))
                for dest,src in zip(x,self.x):
                    t.index_select(src,0,ids,out=dest)
        if timed:
            marks[1].record()
        if not split:
            self.launch(sub,self.x,self.out,mode=="indexed")
        else:
            main = t.cuda.current_stream()
            for req,(x,out,side) in zip(requests,self.buffers,strict=True):
                if mode=="dual":
                    side.wait_stream(main)
                    with t.cuda.stream(side):
                        self.launch(req,x,out)
                else:
                    self.launch(req,x,out)
            if mode=="dual":
                for _,_,side in self.buffers:
                    main.wait_stream(side)
        if timed:
            marks[2].record()
        if split:
            for ids,(x,out,_) in zip(indices,self.buffers,strict=True):
                for i,(dest,src) in enumerate(zip(self.x[:3]+self.out,x[:3]+out,strict=True)):
                    dest.index_copy_(1 if 3<=i<=5 else 0,ids,src)
        if timed:
            marks[3].record()
            t.cuda.synchronize()
            wall = 1000*(time.perf_counter()-begin)
            return [wall]+[a.elapsed_time(b) for a,b in zip(marks,marks[1:])]
        t.cuda.synchronize()
        return [z.clone() for z in self.x[:3]+self.out]


def profile(bench, modes, sub, high, rounds=6):
    rows = {m:[] for m in modes}
    for m in modes:
        for _ in range(2):
            bench.run(m,sub,high)
    for i in range(rounds):
        for m in (modes if i%2==0 else modes[::-1]):
            rows[m].append(bench.run(m,sub,high,True))
    return rows


def run(job, root):
    n, high, low, mode = (job[k] for k in ("n","high","low","mode"))
    bench = Bench(root/"lib/route22.so", root.parent/"next22/a/step-cpu.npz",n)
    maskset = masks(n,(root/"inputs/s1-both.bin").read_bytes())
    h,l = [t.full((n,),v,dtype=t.int32,device="cuda") for v in (high,low)]
    fine, coarse = [bench.run("original",v,high) for v in (h,l)]
    rows = {}
    for name in (list(maskset) if job["block"]==1 else list(maskset)[::-1]):
        mask = maskset[name]
        positions = t.from_numpy(mask).cuda()
        sub = t.where(positions,h,l)
        ref = [t.where(positions.reshape((1,n,1) if 3<=i<=5 else (n,)+(1,)*(x.ndim-1)),x,y)
               for i,(x,y) in enumerate(zip(fine,coarse,strict=True))]
        target = bench.run(mode,sub,high)
        if mode != "original":
            check(not bench.bad.any().item() and np.array_equal(bench.order.cpu().numpy(),permute(mask)),
                  "unstable partition or quota")
        for value in ref+target:
            check(t.isfinite(value).all().item(),"invalid output")
        check(int(target[-1].min())>=0,"invalid requests")
        ctrl = bench.run("original",sub,high)
        again = bench.run(mode,sub,high)
        issue = difference(ref,ctrl) or difference(ref,target) or difference(target,again)
        near = int((target[-2]<=1e-3).sum().item())
        entry = dict(mask=signature(positions),output=[signature(x) for x in target], first=issue,
                     high=int(mask.sum()),near_plane=near,newton_sum=int(target[-1].sum()),
                     mixed_warps=int(np.sum(np.ptp(mask.reshape(-1,32).astype(int),axis=1))))
        if issue is None:
            modes = ["original"] if mode=="original" else ["original",mode]
            if job["block"]==2:
                modes.reverse()
            times = profile(bench,modes,sub,high)
            med = {k:statistics.median(x[0] for x in seq) for k,seq in times.items()}
            entry.update(samples=times,wall_median_ms=med,saving=1-med[mode]/med["original"])
        rows[name] = entry
        print(name,entry.get("wall_median_ms"),issue,flush=True)
    exact = all(v["first"] is None for v in rows.values())
    uniform = {}
    if exact and mode=="original":
        for v,req in ((high,h),(low,l)):
            uniform[str(v)] = profile(bench,["original"],req,high)["original"]
    return dict(exact=exact,rows=rows,uniform=uniform,fields=FIELDS,
                columns_ms=["wall","partition_pack","solve","restore"],
                scope="Same stored Go2 states, single action, feet-plane kernel. Mask routing included. No PPO, prediction, general contact fallback or E12.")
