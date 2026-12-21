"""At graph capture only, assign a deterministic solver to each physical launch width."""
from contextlib import contextmanager
from unittest.mock import patch
from robofidelity import rounded21 as exact,fuse_line
from robofidelity.speed_solver import require

MODES=(*exact.MODES,"shape")


def choose(nworld):
    require(0<nworld<=4096 and nworld%128==0,"untested layout")
    # Conservative boundary. Even the near-full 3968 calibration had only a
    # small lead and the full graph lost, so reserve the wide end for mvjt.
    return "roundjt" if nworld<=3072 else "mvjt"


@contextmanager
def install(mode):
    if mode!="shape":
        with exact.install(mode) as hooks:yield hooks
        return
    from mujoco_warp._src import solver as s
    with exact.install("roundjt") as fused:
        contact=s._linesearch
        mass=fuse_line.dispatch(False)
        route={}
        def mixed(m,d,ctx):
            which=choose(d.nworld)
            name=str(d.nworld)+"/"+which
            route[name]=route.get(name,0)+1
            if which=="roundjt":return contact(m,d,ctx)
            # Same pinned small dense problem, JT/gradient shared by both routes.
            require(m.nv==18 and m.nq==19 and not m.is_sparse and not m.neq and m.nmaxcondim==3
                    and d.M.ndim==2 and d.M.device.is_cuda and ctx.compact_d_full is None
                    and m.block_dim.linesearch_iterative==32 and not s._use_incremental(m),"wide graph")
            return mass(m,d,ctx,True)
        with patch.object(s,"_linesearch",mixed):
            yield dict(requested=mode,by_width=route,contact=fused)
        require(any("roundjt" in k for k in route) and any("mvjt" in k for k in route),"both paths required")
