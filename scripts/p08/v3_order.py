"""Local MJWarp 4.0.0 Go2 experiment. Enter setting() before building Plant.

    with setting(joints=True, contacts=True):
        ...  # build fresh plants and capture graphs here

One extra Warp launch per physics step. No extra buffers or host-side reads.
Existing graphs are immutable: discard test plants/graphs after the experiment.
The global contact pool is intentionally left in MJWarp order. The elliptic
Hessian reduction over that pool can still vary independently of row order.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import os

_SOURCE = 'aa2e774fc4662125eb911b4557a16c722e8ed953a13ce55707ca5fa6ccd234b3'


@lru_cache(maxsize=1)
def _kernel():
    import warp as wp

    @wp.func
    def swap(x: wp.array2d[float], w: int, i: int, j: int):
        a = x[w, i]
        x[w, i] = x[w, j]
        x[w, j] = a

    @wp.func
    def precedes(a: int, b: int, geom: wp.array[wp.vec2i], local_id: wp.array[int]):
        # geomcollisionid is the narrow-phase per-pair point index. This also
        # covers multi-point contacts with the trunk and leg collision shapes.
        ga = geom[a]
        gb = geom[b]
        if ga[0] != gb[0]:
            return ga[0] < gb[0]
        if ga[1] != gb[1]:
            return ga[1] < gb[1]
        return local_id[a] < local_id[b]

    @wp.func
    def place(w: int, row: int, c: int, ids: wp.array2d[int], address: wp.array2d[int]):
        for k in range(3):
            ids[w, row + k] = c
            address[c, k] = row + k

    @wp.kernel(enable_backward=False)
    def order(joints: int, contacts: int, nf: wp.array[int], nl: wp.array[int],
              nefc: wp.array[int], dof_row: wp.array2d[int], ids: wp.array2d[int],
              jac: wp.array3d[float], pos: wp.array2d[float], margin: wp.array2d[float],
              mass: wp.array2d[float], vel: wp.array2d[float], aref: wp.array2d[float],
              loss: wp.array2d[float], geom: wp.array[wp.vec2i], local_id: wp.array[int],
              address: wp.array2d[int]):
        w = wp.tid()
        friction = nf[w]
        first = friction + nl[w]
        end = nefc[w]
        # Preserve the original overflow handling and never split a contact.
        if end > ids.shape[1] or first > end or (end - first) % 3 != 0:
            return
        if joints != 0:
            # No equalities/tendons. The twelve positive friction coefficients
            # belong to DOFs 6..17. Limit rows are sparse in *count*, even
            # though each assembled Jacobian is dense. Never mix the groups.
            for i in range(first):
                source = int(i)
                if i < friction and friction == 12:
                    source = dof_row[w, i + 6]
                else:
                    stop = first
                    if i < friction:
                        stop = friction
                    for j in range(i + 1, stop):
                        if ids[w, j] < ids[w, source]:
                            source = j
                if source != i:
                    left = ids[w, i]
                    right = ids[w, source]
                    ids[w, i] = right
                    ids[w, source] = left
                    if i < friction:
                        dof_row[w, left] = source
                        dof_row[w, right] = i
                    # Dense friction and hinge kernels write exactly nv columns.
                    # Type is constant within each group. Jqvel is still zero.
                    for k in range(18):
                        a = jac[w, i, k]
                        jac[w, i, k] = jac[w, source, k]
                        jac[w, source, k] = a
                    swap(pos, w, i, source)
                    swap(margin, w, i, source)
                    swap(mass, w, i, source)
                    swap(vel, w, i, source)
                    swap(aref, w, i, source)
                    swap(loss, w, i, source)
        if contacts != 0:
            # At this point only id and efc_address have been written for
            # contacts. MJWarp computes the actual J and scalar fields next.
            for i in range(first + 3, end, 3):
                c = ids[w, i]
                dst = int(i)
                while dst > first:
                    prev = ids[w, dst - 3]
                    if not precedes(c, prev, geom, local_id):
                        break
                    place(w, dst, prev, ids, address)
                    dst -= 3
                if dst != i:
                    place(w, dst, c, ids, address)

    return order


def _launch(d, joints, contacts):
    import warp as wp
    e, c = d.efc, d.contact
    wp.launch(_kernel(), dim=d.nworld, block_dim=32, device=e.id.device, inputs=[
        int(joints), int(contacts), d.nf, d.nl, d.nefc, d.dof_frictionadr,
        e.id, e.J, e.pos, e.margin, e.D, e.vel, e.aref, e.frictionloss,
        c.geom, c.geomcollisionid, c.efc_address])


@contextmanager
def setting(*, joints=True, contacts=True):
    """Canonicalize DOF/limit and/or contact rows on the local diagnostic lane.

    Both False gives a stock control. No solver, tolerance or deterministic
    flags are changed. The yielded counter counts Python construction calls,
    including graph capture, and excludes graph replays.
    """
    counts = dict(launches=0)
    if not joints and not contacts:
        yield counts
        return
    from p08.v3_scope import require_lab
    require_lab()
    from mujoco_warp._src import constraint as c, types
    if sha256(Path(c.__file__).read_bytes()).hexdigest() != _SOURCE:
        raise RuntimeError('MJWarp constraint implementation changed')
    original, factory = c.make_constraint, c._efc_contact_jac_dense
    active = ContextVar('p08_row_data', default=None)
    enabled = ContextVar('p08_order_enabled', default=False)

    def assemble(m, d):
        if not enabled.get():
            return original(m, d)
        if ((m.nv, m.nq, m.njnt, m.ngeom, m.nmaxcondim) != (18, 19, 13, 66, 3)
                or m.nflex or m.npair or m.ntendon or m.neq or m.is_sparse
                or m.flg_adhesion or m.flg_surfacevel
                or m.opt.cone != types.ConeType.ELLIPTIC
                or m.opt.integrator != types.IntegratorType.EULER
                or m.opt.solver != types.SolverType.NEWTON
                or d.contact.efc_address.shape[1] < 3 or d.efc.J.shape[2] < 18):
            raise ValueError('requires frozen rigid Go2 dense elliptic model')
        ticket = active.set(d)
        before = counts['launches']
        try:
            result = original(m, d)
            if counts['launches'] != before + 1:
                raise RuntimeError('missing or repeated dense Go2 assembly hook')
            return result
        finally:
            active.reset(ticket)

    def ordered_jac(*args, **kwargs):
        # constraint.py:5748,5889,5959. The factory is evaluated just before
        # launch_tiled, after contact.init and Jqvel.zero_, on the same stream.
        d = active.get()
        if d is not None:
            _launch(d, joints, contacts)
            counts['launches'] += 1
        return factory(*args, **kwargs)

    token = enabled.set(True)
    try:
        c.make_constraint, c._efc_contact_jac_dense = assemble, ordered_jac
        yield counts
    finally:
        c.make_constraint, c._efc_contact_jac_dense = original, factory
        enabled.reset(token)
