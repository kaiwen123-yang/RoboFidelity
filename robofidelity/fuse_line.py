"""Pinned 18 DoF Go2 line-search variants, generated in the worker only.
MJWarp source and kernels copyright 2025 The Newton Developers, Apache-2.0.
No change to the original cache, model, objective, tolerance or exit rules.
"""
from contextlib import contextmanager
from functools import lru_cache
import hashlib
import inspect
import linecache
from pathlib import Path
from unittest.mock import patch
from robofidelity.speed_solver import require
from robofidelity import accel_solver

SUPPORT = "8b40cae428e852e8fc0533ce799c789ef1c774af61ba9c24e9eb7779ea704d3f"
MODES = ("fixed","jt18","mv","mvjt","mv3","mv3jt")


def replace_once(src, before, after, count=1):
    require(src.count(before)==count, "upstream changed: "+before)
    return src.replace(before,after)


def specialize(src, launch, three):
    """One lane owns one of the 18 rows. It reads the same sparse walk as mul_m_kernel."""
    symbol = "_rf_line_mass3" if three else "_rf_line_mass"
    src = replace_once(src,"def _linesearch_iterative_kernel(","def "+symbol+"(")
    src = replace_once(src,"ctx_mv_in: wp.array2d[float],",
                       "rf_row: wp.array[int], rf_col: wp.array[int], rf_adr: wp.array[int], rf_m: wp.array2d[float],")
    src = replace_once(src,"ctx_mv_in[worldid, dofid]","rf_mv",2)
    require(src.count("for dofid in range(tid, nv, wp.block_dim()):")==2,"lane use changed")
    # Keep the accumulated scalar in its own lane through the final Ma update.
    src = replace_once(src,"    ne = ne_in[worldid]", """    rf_mv = float(0.0)
    if tid < 18:
      for rf_k in range(rf_row[tid], rf_row[tid+1]):
        rf_mv += rf_m[worldid, rf_adr[rf_k]] * ctx_search_in[worldid, rf_col[rf_k]]

    ne = ne_in[worldid]""")
    if three:
        src = replace_once(src,"for i in range(nv):","for i in range(18):")
        src = replace_once(src,"dim = contact_dim_in[conid]","dim = 3")
        src = replace_once(src,"for j in range(1, dim):","for j in range(1, 3):")
        src = replace_once(src,"ne = ne_in[worldid]","ne = 0")
    launch = replace_once(launch,"def _linesearch_iterative(","def rf_dispatch(")
    launch = replace_once(launch,"_linesearch_iterative_kernel(",symbol+"(")
    launch = replace_once(launch,"      ctx.mv,","      m.M_mulm_rowadr, m.M_mulm_col, m.M_mulm_madr, d.M,")
    return src+"\n"+launch


@lru_cache(None)
def dispatch(three):
    from mujoco_warp._src import solver as s, support
    require(hashlib.sha256(Path(support.__file__).read_bytes()).hexdigest()==SUPPORT,"mass helper drift")
    src=specialize(inspect.getsource(s._linesearch_iterative_kernel),
                   inspect.getsource(s._linesearch_iterative),three)
    name="<rf-fused-line-"+str(int(three))+">"
    linecache.cache[name]=(len(src),None,src.splitlines(True),name)
    scope=dict(vars(s))
    exec(compile(src,name,"exec"),scope)
    return scope["rf_dispatch"]


@contextmanager
def install(mode):
    from mujoco_warp._src import solver as s, types
    require(mode in MODES,"unknown method")
    with accel_solver.install("jt18" if mode=="jt18" or mode.endswith("jt") else "fixed") as prev:
        info=dict(mode=mode,prior=prev,fused_dispatches=0)
        if not mode.startswith("mv"):
            yield info
            return
        target=dispatch("3" in mode)
        def search(m,d,ctx):
            require(m.nv==18 and m.nq==19 and not m.is_sparse and m.neq==0 and m.nmaxcondim==3
                    and m.opt.integrator==types.IntegratorType.EULER and m.opt.solver==types.SolverType.NEWTON
                    and m.opt.cone==types.ConeType.ELLIPTIC and not s._use_incremental(m)
                    and ctx.compact_d_full is None and d.M.ndim==2 and d.M.device.is_cuda
                    and m.block_dim.linesearch_iterative==32 and m.M_mulm_rowadr.shape[0]==19,
                    "unsupported mass layout")
            info["fused_dispatches"]+=1
            return target(m,d,ctx,True)
        with patch.object(s,"_linesearch",search):
            yield info
        require(info["fused_dispatches"]>0,"not exercised")
