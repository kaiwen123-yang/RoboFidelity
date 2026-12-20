"""Go2-only forward Newton ablations. No edits to the installed solver.
The three-operation comparator reuses P08's v3_fusion, with explicit attribution.
"""
from contextlib import contextmanager
from functools import lru_cache
from unittest.mock import patch
from robofidelity.speed_solver import install as guard, require

MODES = ("fixed", "grad18", "jt18")


@lru_cache(None)
def kernel():
    import warp as wp

    @wp.kernel(module="unique",enable_backward=False,grid_stride=False)
    def grad18(smooth:wp.array2d[float], contact:wp.array2d[float], ma:wp.array2d[float],
               done:wp.array[bool], grad:wp.array2d[float], norm:wp.array[float],
               decrement:wp.array[float], scale:wp.array[float], unchanged:wp.array[bool]):
        w,lane = wp.tid()
        if lane == 0:
            unchanged[w] = False
        if done[w]:
            return
        term = float(0.0)
        if lane < 18:
            x = ma[w,lane] - smooth[w,lane] - contact[w,lane]
            grad[w,lane] = x
            term += x*x
        total = wp.tile_reduce(wp.add,wp.tile(term,preserve_type=True))
        if lane == 0:
            norm[w] = total[0]
            decrement[w] = 0.0
            scale[w] = 1.0
    return grad18


@contextmanager
def install(mode):
    import warp as wp
    from mujoco_warp._src import solver as s
    from p08 import v3_fusion
    require(mode in MODES,"invalid kernel")
    with guard("fixed"):
        info = dict(mode=mode,paired=0,dispatch=0)
        if mode=="fixed":
            yield info
            return
        scope = s._update_gradient.__globals__
        original = scope["rf_grad"]
        pending = []
        class Proxy:
            def __getattr__(self,name):
                return getattr(wp,name)
            def launch(self,k,*a,**kw):
                if k is s._update_gradient_zero_grad_dot(False):
                    require(not pending and not a,"initialization order")
                    pending.append(kw)
                    return
                return wp.launch(k,*a,**kw)

        def grad(m,d,ctx):
            require(m.nv==18 and not m.is_sparse and not s._use_incremental(m)
                    and d.qacc.device.is_cuda and len(pending)==1,"nonrigid or unmatched dispatch")
            init = pending.pop()
            require(init["dim"]==d.nworld and init["outputs"][0].ptr==ctx.grad_dot.ptr and
                    init["inputs"][-1].ptr==ctx.done.ptr,"wrong solve")
            info["paired"] += 1
            launch = wp.launch_tiled
            def substitute(k,*a,**kw):
                require(k is s._update_gradient_grad_tiled and not a and kw["block_dim"]==32
                        and kw["dim"]==d.nworld,"gradient width")
                info["dispatch"] += 1
                if mode=="grad18":
                    return launch(kernel(),dim=d.nworld,inputs=kw["inputs"][1:],
                                  outputs=[*kw["outputs"],*init["outputs"][1:]],block_dim=32)
                # In jt18 the preceding fused constraint readout already produced these outputs.
            with patch.object(wp,"launch_tiled",substitute):
                original(m,d,ctx)
        update = v3_fusion.build(s) if mode=="jt18" else s._update_constraint
        with patch.object(s,"_update_constraint",update), patch.dict(scope,dict(wp=Proxy(),rf_grad=grad)):
            yield info
        require(not pending and info["paired"]==info["dispatch"]>0,"incomplete Newton substitution")
