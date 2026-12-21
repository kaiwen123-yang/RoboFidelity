"""Experimental end-of-line constraint evaluation, for the pinned dense Go2 only.
Derived at runtime from the local MJWarp solver, Copyright 2025 The Newton
Developers (Apache-2.0).  Order of the tangential norm and the evaluator is kept.
"""
from contextlib import contextmanager
from functools import lru_cache
import hashlib
import inspect
import linecache
from pathlib import Path
from unittest.mock import patch
from robofidelity import fuse_line as prior
from robofidelity.speed_solver import require

MODES=("fixed","jt18","mvjt","lineforce","massforce","conejt")
change=prior.replace_once


def helper(text):
    # Extract only the non-incremental per-row expressions from the pinned kernel.
    begin=text.index("    efc_D = efc_D_in[worldid, efcid]")
    end=text.index("    if wp.static(TRACK_CHANGES):",begin)
    body=text[begin:end]
    require("res = _eval_constraint(" in body and "efc_state_out[worldid, efcid] = new_state" in body,
            "contact source")
    return """@wp.func
def rf_constraint_row(worldid: int, efcid: int, opt_impratio_invsqrt: wp.array[float],
    ne_in: wp.array[int], nf_in: wp.array[int], contact_friction_in: wp.array[types.vec5],
    contact_dim_in: wp.array[int], contact_efc_address_in: wp.array2d[int],
    efc_type_in: wp.array2d[int], efc_id_in: wp.array2d[int],
    efc_D_in: wp.array2d[float], efc_frictionloss_in: wp.array2d[float],
    nacon_in: wp.array[int], ctx_Jaref_in: wp.array2d[float],
    efc_force_out: wp.array2d[float], efc_state_out: wp.array2d[int]):
""" + body


def build(src,launcher,update,mass):
    symbol="_rf_line_mass" if mass else "_linesearch_iterative_kernel"
    if mass:
        code=prior.specialize(src,launcher,False)
    else:
        code=src+"\n"+change(launcher,"def _linesearch_iterative(","def rf_dispatch(")
    code=change(code,symbol+"(","_cost21_massforce(" if mass else "_cost21_lineforce(",2)
    code=change(code,"    ctx_ls_exhausted_out: wp.array[bool],","""    ctx_ls_exhausted_out: wp.array[bool],
    rf_force: wp.array2d[float], rf_state: wp.array2d[int],""")
    code=change(code,"      ctx.ls_exhausted,","      ctx.ls_exhausted, d.efc.force, d.efc.state,")
    anchor="      ctx_Jaref_out[worldid, efcid] += alpha * ctx_jv_in[worldid, efcid]"
    code=change(code,anchor,anchor+"""

    # All rows of the cone must see the updated residual, even across lanes.
    _syncthreads()
    for rf_r in range(tid, nefc, wp.block_dim()):
      rf_constraint_row(worldid, rf_r, opt_impratio_invsqrt, ne_in, nf_in,
          contact_friction_in, contact_dim_in, contact_efc_address_in, efc_type_in,
          efc_id_in, efc_D_in, efc_frictionloss_in, nacon_in, ctx_Jaref_out, rf_force, rf_state)
""")
    return helper(update)+"\n"+code


@lru_cache(None)
def dispatch(mass):
    from mujoco_warp._src import solver as s,support
    require(hashlib.sha256(Path(support.__file__).read_bytes()).hexdigest()==prior.SUPPORT,"support drift")
    code=build(*(inspect.getsource(f) for f in
                 (s._linesearch_iterative_kernel,s._linesearch_iterative,s._update_constraint_efc)),mass)
    path="<cost21-force-"+str(int(mass))+">"
    linecache.cache[path]=(len(code),None,code.splitlines(True),path)
    ns=dict(vars(s))
    exec(compile(code,path,"exec"),ns)
    return ns["rf_dispatch"]


@contextmanager
def install(mode):
    from mujoco_warp._src import solver as s,types
    import warp as wp
    require(mode in MODES,"method")
    if mode in prior.MODES:
        with prior.install(mode) as hooks:yield hooks
        return
    mass=mode!="lineforce"
    with prior.install("jt18" if mode=="conejt" else "fixed") as hooks:
        fused=dispatch(mass)
        old=s._update_constraint
        pending=[]
        stats=dict(mode=mode,prior=hooks,combined=0,elided=0,unmodified=0)
        def search(m,d,ctx):
            require(not pending and m.nv==18 and m.nq==19 and not m.is_sparse and not m.neq
                    and m.nmaxcondim==3 and m.opt.cone==types.ConeType.ELLIPTIC
                    and m.opt.integrator==types.IntegratorType.EULER and m.opt.solver==types.SolverType.NEWTON
                    and m.block_dim.linesearch_iterative==32 and not s._use_incremental(m)
                    and d.M.ndim==2 and d.M.device.is_cuda and ctx.compact_d_full is None,"unsupported graph")
            if not mass:
                s._mul_m_compact_aware(m,d,ctx,ctx.mv,ctx.search,ctx.done)
            fused(m,d,ctx,True)
            pending.append(ctx)
            stats["combined"]+=1
        def constraint(m,d,ctx,track_changes=False,stable_fast=False):
            if not pending:
                stats["unmodified"]+=1
                return old(m,d,ctx,track_changes,stable_fast)
            require(not track_changes and not stable_fast and pending.pop() is ctx,"iteration binding")
            expected=s._update_constraint_efc(False,bool(m.opt.deterministic & types.DeterminismType.ATOMICS))
            launch=wp.launch
            def omit(kernel,*args,**kw):
                if kernel is expected:
                    require(kw["outputs"][0].ptr==d.efc.force.ptr and
                            kw["outputs"][1].ptr==d.efc.state.ptr,"wrong outputs")
                    stats["elided"]+=1
                    return
                return launch(kernel,*args,**kw)
            with patch.object(wp,"launch",omit):
                old(m,d,ctx,track_changes,stable_fast)
            require(stats["elided"]==stats["combined"],"unexpected launches")
        with patch.object(s,"_linesearch",search),patch.object(s,"_update_constraint",constraint):
            yield stats
        require(not pending and stats["combined"]==stats["elided"]>0,"unused contact path")
