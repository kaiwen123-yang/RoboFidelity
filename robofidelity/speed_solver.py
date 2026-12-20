"""Guarded Go2-only forward solver variants; no in-place edits to MJWarp or frozen sources.

MJWarp and the original solver are Copyright 2025 The Newton Developers, Apache-2.0.
Specializations are built from the user's pinned installation in the test process.
"""
from contextlib import contextmanager
from functools import lru_cache
import hashlib
import inspect
import linecache
from pathlib import Path
from unittest.mock import patch

MODES=("fixed","j18","cone3","warp32","early","tail","h64","tail64","combo")


def require(ok,why):
    if not ok:raise ValueError(why)


@lru_cache(maxsize=4)
def line_factory(mode):
    from mujoco_warp._src import solver
    source=inspect.getsource(solver._linesearch_iterative_kernel)
    label="_speed_line_"+mode
    def change(a,b,n=1):
        nonlocal source
        require(source.count(a)==n,"unexpected kernel shape "+a)
        source=source.replace(a,b)
    change("def _linesearch_iterative_kernel(","def "+label+"(")
    # Preserve accumulation order. Keep the outer loop over active constraints dynamic.
    change("for i in range(nv):","for i in range(18):")
    change("for dofid in range(tid, nv, wp.block_dim()):","for dofid in range(tid, 18, wp.block_dim()):",2)
    if mode in ("cone3","warp32","combo"):
        change("dim = contact_dim_in[conid]","dim = 3")
        change("for j in range(1, dim):","for j in range(1, 3):")
        change("ne = ne_in[worldid]","ne = 0")
    if mode in ("warp32","combo"):
        change('snippet="WP_TILE_SYNC();"','snippet="__syncwarp();"')
    name="<rf-speed20-"+mode+">"
    linecache.cache[name]=(len(source),None,source.splitlines(True),name)
    ns=dict(vars(solver))
    exec(compile(source,name,"exec"),ns)
    return ns[label]


@contextmanager
def install(mode):
    """Nest inside rf_train.physics(..., 'fixed') during graph construction only."""
    from contextlib import ExitStack
    from mujoco_warp._src import solver as s,types
    import warp as wp
    from p08 import v3_solver,v3_reduce
    require(mode in MODES,"unknown variant")
    require(hashlib.sha256(Path(s.__file__).read_bytes()).hexdigest()==v3_reduce.PIN,"solver changed")
    scope=s._update_gradient.__globals__
    require(scope is not vars(s) and "rf_grad" in scope,"pinned deterministic adapter required")
    info=dict(mode=mode,line=0)
    with ExitStack() as stack:
        if mode in ("j18","cone3","warp32","combo"):
            original=s._linesearch_iterative
            factory=line_factory(mode)
            def specialized(m,d,ctx,fuse_jv):
                require(m.nv==18 and m.nq==19 and m.neq==0 and m.nmaxcondim==3 and
                        m.opt.cone==types.ConeType.ELLIPTIC and m.opt.solver==types.SolverType.NEWTON
                        and m.block_dim.linesearch_iterative==32 and not m.is_sparse and
                        fuse_jv and d.qacc.device.is_cuda and d.contact.efc_address.shape[1]>=3,
                        "Go2 dense single-warp path only")
                info["line"]+=1
                return original(m,d,ctx,fuse_jv)
            stack.enter_context(patch.object(s,"_linesearch_iterative_kernel",factory))
            stack.enter_context(patch.object(s,"_linesearch_iterative",specialized))
        if mode in ("early","tail","h64","tail64","combo"):
            variant="tail64" if mode=="combo" else mode
            info["newton"]=stack.enter_context(v3_solver.setting(variant))
            if variant in ("tail","tail64"):
                # rf_train's pinned AST adapter copies the original solver globals.
                # Connect the tail gate to that copy, then discard it after graph capture.
                stack.enter_context(patch.dict(scope,{"_update_gradient_JTDAJ_dense_tiled":s._update_gradient_JTDAJ_dense_tiled}))
        yield info
    if mode in ("j18","cone3","warp32","combo"):require(info["line"]>0,"not dispatched")
