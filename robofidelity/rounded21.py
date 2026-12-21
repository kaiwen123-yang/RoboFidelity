"""Keep the line kernel's original flags. Round only the transplanted contact operations.
Runtime derivative of MJWarp's Newton solver (Newton Developers, Apache-2.0).
"""
from contextlib import contextmanager
from functools import lru_cache
import inspect
import linecache
from unittest.mock import patch
from robofidelity import contact21 as raw

MODES=("fixed","mvjt","roundforce","roundmass","roundjt")
ARITHMETIC='''
@wp.func_native(snippet="""
#ifdef __CUDA_ARCH__
    return __fsqrt_rn(a);
#else
    return sqrtf(a);
#endif
""")
def rf_root(a: float) -> float: ...

@wp.func_native(snippet="""
#ifdef __CUDA_ARCH__
    return __fdiv_rn(a, b);
#else
    return a / b;
#endif
""")
def rf_div(a: float, b: float) -> float: ...

@wp.func
def rf_safe(a: float, b: float) -> float:
    return rf_div(a, wp.where(b != 0.0, b, types.MJ_MINVAL))
'''


@lru_cache(None)
def dispatch(mass):
    from mujoco_warp._src import solver as s
    from pathlib import Path
    import hashlib
    from mujoco_warp._src import support
    raw.require(hashlib.sha256(Path(support.__file__).read_bytes()).hexdigest()==raw.prior.SUPPORT,
                "support changed")
    helper="\n".join(inspect.getsource(f.func) for f in (s._eval_elliptic_middle,s._eval_constraint))
    helper=raw.change(helper,"wp.sqrt(TT)","rf_root(TT)")
    helper=raw.change(helper,"math.safe_div(","rf_safe(",3)
    helper=raw.change(helper,"_eval_elliptic_middle(","rf_middle(",2)
    helper=raw.change(helper,"_eval_constraint(","rf_eval(")
    line=raw.build(*(inspect.getsource(f) for f in
         (s._linesearch_iterative_kernel,s._linesearch_iterative,s._update_constraint_efc)),mass)
    line=raw.change(line,"res = _eval_constraint(","res = rf_eval(")
    code=ARITHMETIC+helper+"\n"+line.replace("_cost21_","_rounded21_")
    path="<rounded21-"+str(int(mass))+">"
    linecache.cache[path]=(len(code),None,code.splitlines(True),path)
    ns=dict(vars(s))
    exec(compile(code,path,"exec"),ns)
    return ns["rf_dispatch"]


@contextmanager
def install(mode):
    raw.require(mode in MODES,"unknown rounded path")
    base={"roundforce":"lineforce","roundmass":"massforce","roundjt":"conejt"}.get(mode,mode)
    with patch.object(raw,"dispatch",dispatch),raw.install(base) as stats:
        yield dict(requested=mode,inner=stats)
