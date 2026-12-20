"""Experimental Go2 forward path. Derive kernels only from the pinned local MJWarp
installation (Copyright 2025 The Newton Developers, Apache-2.0). No model edits.
The active set only shrinks within one Newton solve. Pack it once at crossover.
"""
from contextlib import contextmanager
from functools import lru_cache
from unittest.mock import patch
import inspect
import linecache
import re
import textwrap

from robofidelity.speed_solver import install as guard, require

TARGETS = {
    "_linesearch_iterative_kernel": "line",
    "_update_gradient_JTDAJ_dense_tiled": "hessian",
    "_update_gradient_cholesky": "chol",
    "_update_gradient_grad_tiled": "grad",
    "_kernel.<locals>.cone_by_world": "cone",
}
MODES = ("fixed", "gate128", "line128", "quad32", "quad128", "quad512", "quad1024",
         "stride32", "stride64")


@lru_cache(None)
def _helpers():
    import warp as wp

    @wp.kernel(module="unique", enable_backward=False)
    def crossover(n: wp.array[int], bound: int, tail: wp.array[int]):
        # Always overwrite, including the last iteration on a dense finish.
        left = n[0]
        tail[0] = 0
        if left <= bound:
            tail[0] = left
            n[0] = 0

    @wp.kernel(module="unique", enable_backward=False)
    def collect(done: wp.array[bool], remaining: wp.array[int],
                size: wp.array[int], active: wp.array[int]):
        w = wp.tid()
        if remaining[0] > 0 and not done[w]:
            j = wp.atomic_add(size, 0, 1)
            active[j] = w

    return crossover, collect


def adapt(source, kind):
    """Only change the grid index. Keep done checks, tile shape and arithmetic."""
    source = textwrap.dedent(source)
    name = "rf_indexed_" + kind
    source, n = re.subn(r"def \w+\(", "def " + name +
                         "(rf_ids: wp.array[int], rf_size: wp.array[int],", source)
    require(n == 1 and source.count("wp.tid()") == 1, "unexpected kernel")
    pattern = r"(?m)^([ ]+)(worldid|w)(, *\w+)? *= *wp.tid\(\) *$"

    def index(m):
        pad, world, suffix = m.groups()
        return (pad + "rf_slot" + (suffix or "") + " = wp.tid()\n" +
                pad + "if rf_slot >= rf_size[0]:\n" + pad + "    return\n" +
                pad + world + " = rf_ids[rf_slot]")

    source, n = re.subn(pattern, index, source)
    require(n == 1, "unexpected world address")
    return name, source


@lru_cache(None)
def _mapped(kernel, kind):
    import warp as wp
    f = kernel.func
    name, src = adapt(inspect.getsource(f), kind)
    path = "<rf-tail20-" + kind + ">"
    linecache.cache[path] = (len(src), None, src.splitlines(True), path)
    ns = dict(f.__globals__, **inspect.getclosurevars(f).nonlocals)
    ns["wp"] = wp
    exec(compile(src, path, "exec"), ns)
    return ns[name]


@lru_cache(None)
def _strided(kernel, lanes):
    """Amortize cone skip checks without an extra graph condition or any atomics."""
    f = kernel.func
    src = textwrap.dedent(inspect.getsource(f))
    before, sep, after = src.partition("    a=rows[u]")
    require(sep and before.count("w,u=wp.tid()") == 1 and "result[w,a,b]=value" in after,
            "cone source drift")
    name = "rf_cone_" + str(lanes)
    src = before.replace("def cone_by_world(", "def " + name + "(").replace("w,u=", "w,lane=")
    src += f"    for u in range(lane,171,{lanes}):\n" + textwrap.indent(sep + after, "    ")
    path = "<rf-tail20-" + name + ">"
    linecache.cache[path] = (len(src), None, src.splitlines(True), path)
    ns = dict(f.__globals__, **inspect.getclosurevars(f).nonlocals)
    exec(compile(src, path, "exec"), ns)
    return ns[name]


@contextmanager
def install(mode, *, isolate=False):
    """Used only inside rf_train.physics(..., 'fixed') in a single GPU process."""
    import warp as wp
    from mujoco_warp._src import solver as s
    require(mode in MODES or (isolate and mode == "pack128"), "unknown or rejected variant")
    with guard("fixed"):
        if mode == "fixed":
            yield dict(mode=mode)
            return
        cap = int(re.search(r"\d+$", mode).group())
        if mode.startswith("stride"):
            from p08 import v3_reduce
            cone = v3_reduce._kernel()
            compact = _strided(cone, cap)
            launch = wp.launch
            hooks = dict(mode=mode, calls=0)
            def strided(kernel, *args, **params):
                if kernel is cone:
                    n, cols = params["dim"]
                    require(cols == 171 and not args, "triangle")
                    params["dim"] = (n, cap)
                    kernel = compact
                    hooks["calls"] += 1
                return launch(kernel, *args, **params)
            with patch.object(wp, "launch", strided):
                yield hooks
            require(hooks["calls"] > 0, "missing cone dispatch")
            return
        if mode.startswith("quad"):
            # Cholesky indexing failed bitwise comparison on the pinned device.
            selected = {"line", "hessian", "grad", "cone"}
        elif mode == "pack128":
            selected = set(TARGETS.values())
        else:
            selected = {"line"} if mode.startswith("line") else set()
        crossover, collect = _helpers()
        orig = wp.capture_while
        hooks = dict(mode=mode, cap=cap, solves=0, indexed={}, bypass=0)

        def split(condition, while_body, **kw):
            if while_body is not s._solver_iteration:
                return orig(condition, while_body=while_body, **kw)
            m, d, ctx = kw["m"], kw["d"], kw["ctx"]
            require(m.nv == 18 and not kw["compact"] and not s._use_incremental(m)
                    and d.qacc.device.is_cuda and condition is kw["nsolving"], "unsupported solve")
            if d.nworld <= cap:
                hooks["bypass"] += 1
                return orig(condition, while_body=while_body, **kw)
            hooks["solves"] += 1
            tail = wp.empty(1, dtype=int, device=d.qacc.device)
            # The original count is zero when the first loop exits. Reuse that
            # allocation for immutable list length, separate from the live counter.
            ids = wp.empty(d.nworld, dtype=int, device=d.qacc.device)
            def dense():
                while_body(**kw)
                wp.launch(crossover, dim=1, inputs=[condition, cap, tail])
            orig(condition, while_body=dense)
            if selected:
                wp.launch(collect, dim=d.nworld, inputs=[ctx.done, tail, condition, ids])

            def intercept(launch):
                def bound(kernel, *args, **params):
                    label = getattr(getattr(kernel, "func", None), "__qualname__", "")
                    kind = TARGETS.get(label, TARGETS.get(label.split(".")[0]))
                    if kind in selected:
                        n = params["dim"]
                        require(not args and n == ((d.nworld, 171) if kind == "cone" else d.nworld),
                                "incompatible launch " + kind)
                        params["dim"] = (cap, 171) if kind == "cone" else cap
                        params["inputs"] = [ids, condition, *params["inputs"]]
                        kernel = _mapped(kernel, kind)
                        counts = hooks["indexed"]
                        counts[kind] = counts.get(kind, 0) + 1
                    return launch(kernel, *args, **params)
                return bound

            def sparse():
                with patch.object(wp, "launch_tiled", intercept(wp.launch_tiled)), \
                     patch.object(wp, "launch", intercept(wp.launch)):
                    while_body(**dict(kw, nsolving=tail))
            orig(tail, while_body=sparse)

        with patch.object(wp, "capture_while", split):
            yield hooks
        require(hooks["solves"] + hooks["bypass"] > 0, "missed Newton dispatch")
        if hooks["solves"]:
            require(set(hooks["indexed"]) == selected, "missing tail kernels " + str(hooks))
