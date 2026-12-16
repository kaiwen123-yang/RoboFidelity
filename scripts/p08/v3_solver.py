"""Scoped dense Newton experiments for the Go2 MJWarp 4.0.0 graph.

Use setting(mode) around the warm-up AND the entire graph capture. Replaying
an existing graph is unaffected. Counts in the report are Python dispatches,
not per-world device iterations. No change to the contact set, row capacity,
ordering, tolerance, solver/line-search budgets, or integration step.

MJWarp tests alpha, improvement, gradient and model improvement at the end of
each Newton iteration. The first two are already final after the line search.
The gradient test is also final just before building J^T D J. After updating
the public constraint forces, a world passing any of those same predicates
needs no next search direction. The original finalizer ignores done worlds.
Only a converged world is marked early, so iteration-limit warnings remain
the responsibility of the original finalizer, including on the last step.

The float32 stopping predicates below follow mujoco_warp._src.solver._solve_done
(Copyright 2025 The Newton Developers, Apache-2.0).
"""
from contextlib import contextmanager
from functools import lru_cache, wraps
import hashlib
from pathlib import Path
from threading import get_ident, Lock

MODES = ('stock', 'early', 'tail', 'h64', 'tail64')
_PIN = '2c0c526b07cdd287f40c41e959728a032a99b7d89d079991d51ee3120ca0d761'
_LOCK = Lock()


def _require(condition, message):
    if not condition:
        raise RuntimeError('v3_solver: ' + message)


@lru_cache(maxsize=2)
def _finish_known(with_gradient):
    import warp as wp

    @wp.kernel(module='unique', enable_backward=False)
    def finish_known(
        tolerance: wp.array[float],
        scale: wp.array[float],
        improvement: wp.array[float],
        alpha: wp.array[float],
        grad_dot: wp.array[float],
        niter: wp.array[int],
        nsolving: wp.array[int],
        done: wp.array[bool],
    ):
        w = wp.tid()
        if done[w]:
            return
        tol = tolerance[w % tolerance.shape[0]]
        gain = scale[w] * improvement[w]
        stop = alpha[w] == 0.0 or (gain > 0.0 and gain < tol)
        if wp.static(with_gradient):
            stop = stop or scale[w] * wp.sqrt(grad_dot[w]) < tol
        if stop:
            niter[w] += 1
            done[w] = True
            wp.atomic_add(nsolving, 0, -1)

    return finish_known


def _validate(m, d, ctx, compact, types):
    _require((m.nq, m.nv, m.nv_pad, m.nu) == (19, 18, 20, 12), 'Go2 dimensions')
    _require(not compact and not m.is_sparse and ctx.compact_m_full is None
             and ctx.compact_d_full is None and not (m.opt.enableflags & types.EnableBit.SLEEP),
             'only the full dense solve is supported')
    _require(m.opt.solver == types.SolverType.NEWTON and m.opt.cone == types.ConeType.ELLIPTIC
             and m.opt.integrator == types.IntegratorType.EULER and m.nmaxcondim == 3,
             'Newton / elliptic / Euler contract')
    _require(m.opt.iterations == 100 and m.opt.ls_iterations == 50 and m.opt.graph_conditional
             and m.opt.noslip_iterations == 0, 'unexpected solver loop')
    _require(d.nworld > 0 and d.njmax > 0 and d.njmax % types.TILE_SIZE_JTDAJ_DENSE == 0
             and d.efc.J.shape == (d.nworld, d.njmax, m.nv_pad)
             and ctx.h.shape == (d.nworld, m.nv_pad, m.nv_pad), 'dense storage shape')


@contextmanager
def setting(mode='early'):
    """stock, early (two tests), tail (three), h64 (tile only), tail64 (both).

    Use in a single graph-building thread. Other threads keep native dispatch.
    An incompatible solver or unexpected hook order fails closed.
    """
    _require(mode in MODES, 'unknown mode')
    stats = dict(mode=mode, iteration_calls=0, gate_calls=0, tile_calls=0)
    if mode == 'stock':
        yield stats
        return
    from mujoco_warp._src import solver as s, types
    import mujoco_warp
    import warp as wp
    _require(mujoco_warp.__version__ == '4.0.0' and wp.__version__ == '1.20.0', 'package version')
    _require(hashlib.sha256(Path(s.__file__).read_bytes().replace(b'\r\n', b'\n')).hexdigest() == _PIN,
             'upstream solver.py has changed')
    owner = get_ident()
    tile64 = mode in ('h64', 'tail64')
    tail = mode in ('tail', 'tail64')
    gate = _finish_known(tail) if mode != 'h64' else None
    _require(_LOCK.acquire(blocking=False), 'nested solver settings')
    old_iter = s._solver_iteration
    old_grad = s._update_gradient
    old_tile = s._update_gradient_JTDAJ_dense_tiled
    current = None

    def launch_once():
        m, d, ctx, nsolving, seen = current
        _require(not seen, 'duplicate gate in one solver iteration')
        current[4] = True
        wp.launch(gate, dim=d.nworld,
                  inputs=[m.opt.tolerance, ctx.inertia_scale, ctx.improvement, ctx.alpha, ctx.grad_dot],
                  outputs=[d.solver_niter, nsolving, ctx.done], device=d.qacc.device)
        stats['gate_calls'] += 1

    @wraps(old_iter)
    def iteration(m, d, ctx, nsolving, compact=False):
        nonlocal current
        if get_ident() != owner:
            return old_iter(m, d, ctx, nsolving, compact=compact)
        _validate(m, d, ctx, compact, types)
        _require(current is None and nsolving.shape == (1,), 'iteration state')
        current = [m, d, ctx, nsolving, False]
        try:
            stats['iteration_calls'] += 1
            out = old_iter(m, d, ctx, nsolving, compact=compact)
            _require(gate is None or current[4], 'expected gradient hook absent')
            return out
        finally:
            current = None

    @wraps(old_grad)
    def gradient(m, d, ctx, compact=False):
        if get_ident() != owner:
            return old_grad(m, d, ctx, compact=compact)
        if current is None:
            # Initial direction, before any line search. Never examine alpha here.
            _validate(m, d, ctx, compact, types)
        else:
            _require(m is current[0] and d is current[1] and ctx is current[2], 'mismatched solver buffers')
            if mode == 'early':
                launch_once()
        if not tile64:
            return old_grad(m, d, ctx, compact=compact)
        # Shallow clones share all device arrays. Avoid changing the user's model.
        from dataclasses import replace
        _require(m.block_dim.update_gradient_JTDAJ_dense == 128, 'unexpected dense block size')
        tuned = replace(m, block_dim=replace(m.block_dim, update_gradient_JTDAJ_dense=64))
        stats['tile_calls'] += 1
        return old_grad(tuned, d, ctx, compact=compact)

    @wraps(old_tile)
    def dense_tile(*args, **kwargs):
        # The stock factory is evaluated in Python after the gradient launch and
        # before the Hessian launch on the same stream, including in capture_while.
        if get_ident() == owner and current is not None:
            launch_once()
        return old_tile(*args, **kwargs)

    try:
        s._solver_iteration = iteration
        s._update_gradient = gradient
        if tail:
            s._update_gradient_JTDAJ_dense_tiled = dense_tile
        yield stats
    finally:
        if tail:
            s._update_gradient_JTDAJ_dense_tiled = old_tile
        s._update_gradient = old_grad
        s._solver_iteration = old_iter
        _LOCK.release()
