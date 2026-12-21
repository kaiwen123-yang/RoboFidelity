"""Dense Go2 Newton. Carry the line's Ma and row forces into J^T, gradient and norm.
Kernel sources derived from MJWarp 4.0.0 (Newton Developers, Apache-2.0).
"""
from contextlib import contextmanager
from functools import lru_cache
from unittest.mock import patch
from robofidelity import rounded21 as rounded, contact21 as raw
from robofidelity.speed_solver import require

MODES=("fixed","jt18","mvjt","roundjt","deep","relay")
change=raw.change
SHUFFLE='''
@wp.func_native(snippet="""
#ifdef __CUDA_ARCH__
    return __shfl_sync(0xffffffffu, a, lane);
#else
    return a;
#endif
""")
def rf_broadcast(a: float, lane: int) -> float: ...
'''
SERIAL="""
    if tid < 18:
      for rf_i in range(nefc):
        rf_q += efc_J_in[worldid, rf_i, tid] * rf_force[worldid, rf_i]
"""
RELAY="""
    for rf_base in range(0, nefc, 32):
      rf_lane = float(0.0)
      if rf_base + tid < nefc:
        rf_lane = rf_force[worldid, rf_base + tid]
      for rf_i in range(wp.min(32, nefc-rf_base)):
        rf_f = rf_broadcast(rf_lane, rf_i)
        if tid < 18:
          rf_q += efc_J_in[worldid, rf_base + rf_i, tid] * rf_f
"""
REDUCE="""
    rf_ss = float(0.0)
    if tid < 18:
      rf_qforce[worldid, tid] = rf_q
      rf_g = efc_Ma_out[worldid,tid] - qfrc_smooth_in[worldid,tid] - rf_q
      rf_grad[worldid,tid] = rf_g
      rf_ss = rf_g*rf_g
    rf_v = wp.tile_reduce(wp.add,wp.tile(rf_ss,preserve_type=True))
    if tid == 0:
      rf_norm[worldid] = rf_v[0]
      rf_dec[worldid] = 0.0
      rf_scale[worldid] = 1.0
"""


def extend(code,relay):
    code=change(code,"_cost21_massforce(","_cost21_relay(" if relay else "_cost21_deep(",2)
    code=change(code,"    rf_force: wp.array2d[float], rf_state: wp.array2d[int],","""    rf_force: wp.array2d[float], rf_state: wp.array2d[int],
    rf_qforce: wp.array2d[float], rf_grad: wp.array2d[float], rf_norm: wp.array[float],
    rf_dec: wp.array[float], rf_scale: wp.array[float],""")
    code=change(code,"      ctx.ls_exhausted, d.efc.force, d.efc.state,","""      ctx.ls_exhausted, d.efc.force, d.efc.state,
      d.qfrc_constraint, ctx.grad, ctx.grad_dot, ctx.newton_decrement, ctx.grad_scale,""")
    code=change(code,"    if ctx_done_in[worldid]:","""    if tid == 0:
      ctx_search_unchanged_in[worldid] = False
    if ctx_done_in[worldid]:""")
    end="nacon_in, ctx_Jaref_out, rf_force, rf_state)"
    code=change(code,end,end+"""
    _syncthreads()
    rf_q = float(0.0)
"""+(RELAY if relay else SERIAL)+REDUCE)
    return (SHUFFLE if relay else "")+code


@lru_cache(None)
def make(relay):
    original=raw.build
    def build(*args):
        require(args[-1] is True,"mass dispatch")
        return extend(original(*args),relay)
    with patch.object(raw,"build",build):
        return rounded.dispatch.__wrapped__(True)


@contextmanager
def install(mode):
    import warp as wp
    from p08 import v3_fusion
    from mujoco_warp._src import solver as s
    require(mode in MODES,"variant")
    if mode in ("fixed","mvjt","roundjt"):
        with rounded.install(mode) as hooks:yield hooks
        return
    if mode=="jt18":
        with raw.prior.install(mode) as hooks:yield hooks
        return
    impl=make(mode=="relay")
    with patch.object(rounded,"dispatch",lambda mass:impl),rounded.install("roundjt") as prior:
        dispatch=s._linesearch
        constraint=s._update_constraint
        pending=[]
        data=dict(mode=mode,prior=prior,lines=0,elided=0)
        def search(m,d,ctx):
            require(not pending and m.block_dim.linesearch_iterative==32 and m.nv==18,"warp shape")
            dispatch(m,d,ctx)
            pending.append(ctx)
            data["lines"]+=1
        def update(m,d,ctx,track_changes=False,stable_fast=False):
            if not pending:return constraint(m,d,ctx,track_changes,stable_fast)
            require(pending.pop() is ctx and not track_changes and not stable_fast,"solver pairing")
            launch=wp.launch_tiled
            def skip(kernel,*args,**kw):
                if kernel is not v3_fusion.make():return launch(kernel,*args,**kw)
                targets=(d.qfrc_constraint,ctx.grad,ctx.grad_dot,ctx.newton_decrement,
                         ctx.grad_scale,ctx.search_unchanged)
                require(not args and kw["block_dim"]==32 and kw["dim"]==d.nworld
                        and all(x.ptr==y.ptr for x,y in zip(kw["outputs"],targets,strict=True)),
                        "wrong readout")
                data["elided"]+=1
            with patch.object(wp,"launch_tiled",skip):
                constraint(m,d,ctx,track_changes,stable_fast)
            require(data["lines"]==data["elided"],"missing dispatch")
        with patch.object(s,"_linesearch",search),patch.object(s,"_update_constraint",update):
            yield data
        require(not pending and data["elided"]>0,"unused deep path")
