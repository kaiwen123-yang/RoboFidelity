"""Standalone, CPU-only assembly checks for p08.v3_order.

Run with PYTHONPATH=scripts CODEX_HOOK=0 W61_SLOTS=local-dev-5080
python -B -m p08.v3_order_test /path/to/local/mcp-fast
The fixture contains MCP-RL-w59/outputs and MCP-RL/work/assets/go2.
No trajectory or GPU repeatability claims are made by this test.
"""
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np
from p08 import v3_order

XML = ('MCP-RL-w59/outputs/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/'
       'w59-b3-a-original-e30-a01/model/G1-project-go2.xml')
SHA = '31bb3a501d6bbf0e282088317cbda94cf6426f5b651a9cfa82320eaf951c446a'
SCALARS = ('pos', 'margin', 'D', 'vel', 'aref', 'frictionloss')


def need(ok, message):
    if not ok:
        raise AssertionError(message)


def synthetic(d):
    """Stress all permutations, independent group switches and padding."""
    rng = np.random.default_rng(314159)
    n, e, c = d.nworld, d.efc, d.contact
    fields = {name: getattr(e, name).numpy() for name in ('J', *SCALARS)}
    for a in fields.values():
        a[:] = rng.normal(size=a.shape)
    ids, adr, dof = e.id.numpy(), c.efc_address.numpy(), d.dof_frictionadr.numpy()
    for a in (ids, adr, dof):
        a.fill(-1)
    geom, point = c.geom.numpy(), c.geomcollisionid.numpy()
    contacts = rng.integers(0, 26, n)
    limits = rng.integers(0, 13, n)
    d.nf.numpy()[:] = 12
    d.nl.numpy()[:] = limits
    d.nefc.numpy()[:] = 12 + limits + 3 * contacts
    pool = rng.permutation(len(adr))
    at = 0
    for w in range(n):
        feet = pool[at:at+contacts[w]]
        at += len(feet)
        geom[feet, 0] = w % 3
        geom[feet, 1] = np.arange(len(feet)) // 4 + 20
        point[feet] = np.arange(len(feet)) % 4
        shuffled = rng.permutation(feet)
        start = 12 + limits[w]
        ids[w, :12] = rng.permutation(np.arange(6, 18))
        dof[w, ids[w, :12]] = np.arange(12)
        ids[w, 12:start] = rng.choice(np.arange(1, 13), limits[w], replace=False)
        ids[w, start:start+3*len(feet)] = np.repeat(shuffled, 3)
        adr[shuffled, :3] = start + np.arange(3*len(feet)).reshape(-1, 3)
    arrays = dict(fields, ids=ids, address=adr, dof=dof)
    pristine = {k: a.copy() for k, a in arrays.items()}
    for joints, contact in ((False, False), (True, False), (False, True), (True, True)):
        expected = {k: a.copy() for k, a in pristine.items()}
        for k, a in arrays.items():
            a[:] = pristine[k]
        at = 0
        for w in range(n):
            start = 12 + limits[w]
            if joints:
                order = np.r_[ids[w, :12].argsort(), 12 + ids[w, 12:start].argsort()]
                for k in ('ids', *SCALARS):
                    expected[k][w, :start] = pristine[k][w, order]
                expected['J'][w, :start, :18] = pristine['J'][w, order, :18]
                expected['dof'][w, 6:] = np.arange(12)
            if contact:
                feet = pool[at:at+contacts[w]]
                expected['ids'][w, start:start+3*len(feet)] = np.repeat(feet, 3)
                expected['address'][feet, :3] = start + np.arange(3*len(feet)).reshape(-1, 3)
            at += contacts[w]
        for _ in range(2):
            v3_order._launch(d, joints, contact)
            for k, a in arrays.items():
                need(np.array_equal(a, expected[k]), f'group order or padding {k} {joints} {contact}')
    # Overflow worlds retain native truncation behavior. No partial block moves.
    d.nefc.numpy()[:] = d.njmax + 2
    for k, a in arrays.items():
        a[:] = pristine[k]
    v3_order._launch(d, True, True)
    need(all(np.array_equal(a, pristine[k]) for k, a in arrays.items()), 'overflow')
    return dict(worlds=n, friction=12*n, limits=int(limits.sum()), contacts=int(contacts.sum()),
                switch_combinations=4, idempotent=True, overflow_unchanged=True)


def snapshot(d, ordered):
    """Index physical rows by world and object, never by packed contact slot."""
    e, c = d.efc, d.contact
    ids = e.id.numpy()
    geom, point, world = c.geom.numpy(), c.geomcollisionid.numpy(), c.worldid.numpy()
    adr, dof = c.efc_address.numpy(), d.dof_frictionadr.numpy()
    fields = [getattr(e, name).numpy() for name in ('type', *SCALARS, 'Jqvel')]
    jac = e.J.numpy()
    out = {}
    for w in range(d.nworld):
        nf = int(d.nf.numpy()[w])
        first = nf + int(d.nl.numpy()[w])
        end = int(d.nefc.numpy()[w])
        need(nf == 12 and first <= end <= d.njmax and (end-first) % 3 == 0, 'unexpected row counts')
        need(np.array_equal(dof[w, ids[w, :nf]], np.arange(nf)), 'incorrect friction address')
        heads = ids[w, first:end:3]
        need(np.all(world[heads] == w), 'contact crossed worlds')
        need(np.array_equal(heads.repeat(3), ids[w, first:end]), 'split contact')
        need(np.array_equal(adr[heads, :3], np.arange(first, end).reshape(-1, 3)), 'inverse contact mapping')
        keys = [(int(geom[i, 0]), int(geom[i, 1]), int(point[i])) for i in heads]
        if ordered:
            need(keys == sorted(keys), 'contact ordering')
            for group in (ids[w, :nf], ids[w, nf:first]):
                need(np.all(np.diff(group) > 0), 'joint ordering')
        for row in range(end):
            if row < first:
                key = (w, 'friction' if row < nf else 'limit', int(ids[w, row]))
            else:
                slot, axis = divmod(row-first, 3)
                key = (w, 'contact', keys[slot], axis)
            need(key not in out, 'duplicate physical identity')
            out[key] = tuple(a[w, row].tobytes() for a in fields) + (jac[w, row, :18].tobytes(),)
    return out


def real(model, d):
    from mujoco_warp._src import constraint as c, forward
    rng = np.random.default_rng(42)
    q = d.qpos.numpy()
    q[:, 2] = rng.uniform(.23, .35, d.nworld)
    q[::3, 7], q[::4, 8], q[::5, 9] = 1.05, -1.60, -.80
    d.qvel.numpy()[:] = rng.normal(0, .15, (d.nworld, model.nv))
    forward.fwd_position(model, d, factorize=False)
    count = int(d.nacon.numpy()[0])
    need(0 < count <= d.naconmax and d.nl.numpy().sum() > 0, 'vacuous contact or limit fixture')
    expected = snapshot(d, False)
    old = c.make_constraint, c._efc_contact_jac_dense
    for _ in range(3):
        perm = rng.permutation(count)
        for name in d.contact.__dataclass_fields__:
            a = getattr(d.contact, name).numpy()
            if len(a):
                a[:count] = a[perm]
        with v3_order.setting() as counts:
            c.make_constraint(model, d)
            need(counts['launches'] == 1, 'assembly hook')
            need(snapshot(d, True) == expected, 'physical row changed')
        need((c.make_constraint, c._efc_contact_jac_dense) == old, 'normal restoration')
    try:
        with v3_order.setting():
            raise InterruptedError
    except InterruptedError:
        need((c.make_constraint, c._efc_contact_jac_dense) == old, 'exception restoration')
    return dict(worlds=d.nworld, contacts=count, limits=int(d.nl.numpy().sum()),
                physical_rows=len(expected), exact_permutations=3, restored=True)


def run(fixture):
    import xml.etree.ElementTree as ET
    import warp as wp
    import mujoco as mj
    import mujoco_warp as mw
    need(os.environ.get('CUDA_VISIBLE_DEVICES') in ('', '-1'), 'disable CUDA before starting the CPU checks')
    wp.init()
    wp.set_device('cpu')
    fixture = Path(fixture).resolve()
    path = fixture/XML
    need(sha256(path.read_bytes()).hexdigest() == SHA, 'Go2 XML hash')
    root = ET.parse(path).getroot()
    root.remove(root.find('sensor'))
    xml = ET.tostring(root, encoding='unicode').replace('/root/autodl-tmp/MCP-RL/work/assets/go2/',
                                                       str(fixture/'MCP-RL/work/assets/go2')+'/')
    m = mj.MjModel.from_xml_string(xml)
    need(np.all(m.geom_condim == 3) and np.array_equal(np.flatnonzero(m.dof_frictionloss > 0),
                                                       np.arange(6, 18)), 'frozen model assumptions')
    model = mw.put_model(m)
    model.opt.tolerance.fill_(float(m.opt.tolerance))
    d = mw.make_data(m, nworld=32, nconmax=32, njmax=160)
    d.qpos.numpy()[:] = m.key_qpos[0]
    return dict(passed=True, device='cpu', xml_sha256=SHA, warp=wp.__version__,
                mjwarp=mw.__version__, real=real(model, d),
                synthetic=synthetic(mw.make_data(m, nworld=256, nconmax=32, njmax=160)))


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('fixture', type=Path)
    args = parser.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    print(json.dumps(run(args.fixture), allow_nan=False))
