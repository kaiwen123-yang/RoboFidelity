"""CPU-only MJWarp 4.0.0 Newton regression on the pinned local Go2 fixture.

In an environment with the matching MJWarp and Warp wheels run
    PYTHONPATH=scripts python -B -m p08.v3_solver_test /path/to/mcp-fast
Optionally append --output /path/to/cpu_solver.json to save the report.
The CLI hides all CUDA devices before importing Warp. No simulator data,
policy weights, training registries, or source fixtures are written.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

XML = ('MCP-RL-w59/outputs/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/'
       'w59-b3-a-original-e30-a01/model/G1-project-go2.xml')
TRAJECTORY = 'MCP-RL-p01-runtime/work/w63/jobs/p01-v1-m630801-s63091-A/support/trajectory.npz'
XML_SHA = '31bb3a501d6bbf0e282088317cbda94cf6426f5b651a9cfa82320eaf951c446a'
TRAJECTORY_SHA = 'ef2137533ab002806982ed6564bbab17bc5b627d9bda13af5e536021d317ab32'
WORLD_COUNT = 6
STEPS = 210
SUBSTEPS = 10
FIELDS = ('solver_niter', 'overflow', 'qpos', 'qvel', 'qacc', 'qacc_warmstart',
          'qfrc_constraint', 'nefc', 'efc.Ma', 'efc.force', 'efc.state')


def require(value, message):
    if not value:
        raise AssertionError(message)


def digest(fields):
    h = sha256()
    for name, array in sorted(fields.items()):
        h.update(name.encode())
        h.update(repr((array.dtype.str, array.shape)).encode())
        h.update(np.ascontiguousarray(array).tobytes())
    return h.hexdigest()


def fixture_data(fixture, mj):
    xml, trajectory = fixture/XML, fixture/TRAJECTORY
    require(sha256(xml.read_bytes()).hexdigest() == XML_SHA, 'unexpected Go2 XML')
    require(sha256(trajectory.read_bytes()).hexdigest() == TRAJECTORY_SHA, 'unexpected input trace')
    tree = ET.parse(xml).getroot()
    tree.remove(tree.find('sensor'))  # same sensor omission and asset remapping as the local fixture
    source = ET.tostring(tree, encoding='unicode').replace(
        '/root/autodl-tmp/MCP-RL/work/assets/go2/', str(fixture/'MCP-RL/work/assets/go2') + '/')
    native = mj.MjModel.from_xml_string(source)
    require(native.opt.timestep == .0002 and native.opt.tolerance == 1.e-8
            and (native.opt.iterations, native.opt.ls_iterations) == (100, 50)
            and native.ngeom == 66 and np.all(native.geom_condim == 3), 'unexpected model')
    with np.load(trajectory, allow_pickle=False) as f:
        control = f['control'][:STEPS//SUBSTEPS]
        require(np.allclose(control[:, 0], .002*np.arange(STEPS//SUBSTEPS), atol=2.e-7), 'input clock')
        control = control.astype('f4')
    q = np.tile(control[0, 1:20], (WORLD_COUNT, 1))
    q[:, 2] += np.linspace(-.003, .015, WORLD_COUNT, dtype='f4')
    v = np.tile(control[0, 20:38], (WORLD_COUNT, 1))
    v[:, 2] -= .03
    v[:, 0] += np.arange(WORLD_COUNT)*.03
    inputs = dict(q=q, v=v, u=control[:, 38:50].copy())
    require(all(np.isfinite(a).all() for a in inputs.values()), 'non-finite input')
    return native, inputs


def simulate(mw, native, inputs, nsteps=STEPS):
    model = mw.put_model(native)
    # MJWarp normally floors the tolerance at 1e-6. Restore the frozen XML value.
    model.opt.tolerance.fill_(float(native.opt.tolerance))
    data = mw.make_data(native, nworld=WORLD_COUNT, nconmax=32, njmax=160)
    require(data.qacc.device.is_cpu and model.nmaxcondim == 3 and not model.is_sparse,
            'expected the dense CPU model')
    mw.reset_data(model, data)
    data.qpos.assign(inputs['q'])
    data.qvel.assign(inputs['v'])
    arrays = {k: getattr(data.efc, k[4:]) if k.startswith('efc.') else getattr(data, k) for k in FIELDS}
    series = {k: [] for k in FIELDS}
    dimensions = set()
    for i in range(nsteps):
        if not i % SUBSTEPS:
            data.ctrl.assign(np.tile(inputs['u'][i//SUBSTEPS], (WORLD_COUNT, 1)))
        mw.step(model, data)
        n = int(data.nacon.numpy()[0])
        require(0 <= n <= data.naconmax, 'contact pool overflow')
        dimensions.update(map(int, data.contact.dim.numpy()[:n]))
        for k, a in arrays.items():
            series[k].append(a.numpy().copy())
    traces = {k: np.stack(values) for k, values in series.items()}
    require(all(np.isfinite(x).all() for x in traces.values()), 'non-finite solver output')
    require(not traces['overflow'].any(), 'overflow recorded')
    return traces, sorted(dimensions)


def compare(ref, observed):
    changes = {}
    for k in FIELDS:
        a, b = ref[k], observed[k]
        require(a.shape == b.shape and a.dtype == b.dtype, 'layout drift ' + k)
        neq = a != b
        if neq.any():
            changes[k] = dict(first_substep=int(np.flatnonzero(neq.reshape(STEPS, -1).any(1))[0]),
                              changed=int(neq.sum()), max_abs=float(np.abs(a.astype('f8')-b).max()))
    return changes


def run(fixture):
    require(os.environ.get('CUDA_VISIBLE_DEVICES') in ('', '-1')
            and os.environ.get('W61_SLOTS') == 'local-dev-5080'
            and os.environ.get('CODEX_HOOK') == '0', 'use the local CPU-only invocation')
    import warp as wp
    import mujoco as mj
    import mujoco_warp as mw
    from mujoco_warp._src import solver
    from p08 import v3_solver, v3_reduce

    wp.init()
    wp.set_device('cpu')
    require(wp.get_device().is_cpu and not wp.is_cuda_available(), 'unexpected visible GPU')
    native, inputs = fixture_data(Path(fixture).resolve(), mj)
    hooks = ('_solver_iteration', '_update_gradient', '_update_gradient_JTDAJ_dense_tiled', '_update_constraint')
    originals = tuple(getattr(solver, name) for name in hooks)

    def restored():
        require(originals == tuple(getattr(solver, name) for name in hooks), 'solver hook not restored')

    ref, dims = simulate(mw, native, inputs)
    nit = ref['solver_niter'].reshape(STEPS, WORLD_COUNT)
    loops = int(nit.max(axis=1).sum())
    require(dims == [3] and nit.max() > 1 and ref['nefc'].max() > 12, 'vacuous contact test')
    baseline = digest(ref)
    rows = []
    # Keep row order fixed for every comparison. Exercise each reduction
    # separately, together, and together with every Newton setting.
    cases = [('native', False, False, mode) for mode in v3_solver.MODES]
    cases += [('cone', True, False, 'stock'), ('grad', False, True, 'stock')]
    cases += [('both', True, True, mode) for mode in v3_solver.MODES]
    for reduction, cone, grad, mode in cases:
        with v3_reduce.setting(cone=cone, grad=grad), v3_solver.setting(mode) as counts:
            observed, actual_dims = simulate(mw, native, inputs)
        restored()
        changes = compare(ref, observed)
        signature = digest(observed)
        require(dims == actual_dims, 'contact dimensions changed')
        if mode != 'stock':
            require(counts['iteration_calls'] == loops, 'Newton loop count changed')
            require(counts['gate_calls'] == (0 if mode == 'h64' else loops), 'gate dispatch count')
            require(counts['tile_calls'] == (loops+STEPS if mode in ('h64', 'tail64') else 0),
                    'tile dispatch count')
        rows.append(dict(reduction=reduction, **counts, sha256=signature,
                         changed_fields=changes, bytes_equal=signature == baseline))
    # Negative control in an independent in-memory model. A high-priority FL
    # keeps its 1-D contact even against the 3-D floor. Maximum is still 3.
    mixed, _ = fixture_data(Path(fixture).resolve(), mj)
    fl = mixed.geom('FL').id
    mixed.geom_condim[fl] = 1
    mixed.geom_priority[fl] = 20
    _, observed_dims = simulate(mw, mixed, inputs, nsteps=1)
    require(observed_dims == [1, 3], 'mixed fixture did not produce both contact types')
    try:
        with v3_reduce.setting(), v3_solver.setting('tail'):
            simulate(mw, mixed, inputs, nsteps=1)
    except ValueError as exc:
        require(str(exc) == 'mixed contact dimensions', 'unrelated rejection')
        reason = str(exc)
    else:
        raise AssertionError('mixed contact dimensions accepted')
    restored()
    sources = [Path(__file__), Path(v3_solver.__file__), Path(v3_reduce.__file__), Path(solver.__file__)]
    return dict(passed=all(not row['changed_fields'] and row['bytes_equal'] for row in rows),
                device='cpu', warp=wp.__version__, mujoco=mj.__version__, mjwarp=mw.__version__,
                source_sha256={p.name: sha256(p.read_bytes()).hexdigest() for p in sources},
                xml_sha256=XML_SHA, trajectory_sha256=TRAJECTORY_SHA, input_sha256=digest(inputs),
                worlds=WORLD_COUNT, steps_per_world=STEPS, commands_per_world=STEPS//SUBSTEPS,
                input_scope='Recorded initial state with fixed per-world perturbations and recorded joint targets.',
                timestep_s=float(native.opt.timestep), solver_limit=int(native.opt.iterations),
                ls_limit=int(native.opt.ls_iterations), tolerance=float(native.opt.tolerance),
                nconmax=32, njmax=160, observed_condim=dims, fields=FIELDS, reference_sha256=baseline,
                min_nefc=int(ref['nefc'].min()), max_nefc=int(ref['nefc'].max()), overflow_events=0,
                max_niter=int(nit.max()), solver_loop_calls=loops, world_iterations=int(nit.sum()),
                solver_hooks_restored=True, cases=rows,
                mixed_condim=dict(geom='FL', priority=20, max_condim=3, observed=observed_dims,
                                  rejected=True, reason=reason),
                excluded={'fused': 'CPU block_dim=1. The fused kernel assigns one lane to each of 18 DOFs '
                                   'and requires a 32-thread block.'},
                scope='Open-loop CPU engineering regression. No GPU timing, parallel reduction, '
                      'CUDA graph, closed-loop policy, or training-equivalence verdict.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('fixture', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    require(os.environ.get('W61_SLOTS', 'local-dev-5080') == 'local-dev-5080'
            and os.environ.get('CODEX_HOOK', '0') == '0', 'local checks only')
    os.environ.update(CUDA_VISIBLE_DEVICES='-1', W61_SLOTS='local-dev-5080', CODEX_HOOK='0')
    result = run(args.fixture)
    text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(text+'\n', encoding='utf-8', newline='\n')
    print(text)
    if not result['passed']:
        raise SystemExit(1)
