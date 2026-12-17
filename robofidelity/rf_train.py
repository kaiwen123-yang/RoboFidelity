"""Independent, single-process Go2 ablations on the pinned MJWarp 4.0.0 stack.

No campaign, lease, target, release or scheduler entry point is used. Only
the numerical sections of the frozen S7 learner and V3 kernels are reused.
"""
from __future__ import annotations

import ast
from contextlib import contextmanager, ExitStack
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
RIGID = "experiments/terrain_memory/p02x/rigid.json"
SOLVERS = {
    # constraint row ordering, cone Hessian accumulation, Newton gradient reduction
    "stock": (False, False, False),
    "order": (True, False, False),
    "cone": (False, True, False),
    "grad": (False, False, True),
    "order_cone": (True, True, False),
    "fixed": (True, True, True),
}
ARMS = ("coupled", "peak", "swap", "band")


def require(condition, why):
    if not condition:
        raise ValueError(why)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def inputs(base):
    sources = json.loads((ROOT / "data/sources.json").read_bytes())
    checked = {}
    for rel, entry in sources["originals"].items():
        if rel.startswith("scripts/") or rel == RIGID:
            checked[rel] = sha(ROOT / rel)
            require(checked[rel] == entry["sha256"], f"Frozen source changed: {rel}")
    require("scripts/p07/gait.py" in checked and RIGID in checked, "incomplete source manifest")
    bundle = json.loads((ROOT / "data/bundles.json").read_bytes())["bundles"]["go2-inputs.zip"]
    for rel, (size, digest) in bundle["members"].items():
        path = base / rel
        require(path.stat().st_size == size and sha(path) == digest, f"Bad Go2 input: {rel}")
    cfg = json.loads((ROOT / RIGID).read_bytes())
    require([cfg[k] for k in ("rollout", "epochs", "minibatch", "episode_decisions",
                              "physics_hz", "feedback_hz", "policy_hz")] ==
            [32, 4, 2048, 600, 5000, 500, 50], "unexpected Go2 budget")
    return cfg, dict(frozen=sources["frozen"], source_count=len(checked),
                     source_manifest=sha(ROOT / "data/sources.json"),
                     go2_bundle=bundle["sha256"], go2_members=len(bundle["members"]),
                     adapter=sha(__file__), cli=sha(ROOT / "tools/rf_train.py"))


def learner_source(probes):
    """Extract arithmetic from a verified file, separate from old job admission.

    Preserve the initialization, episode counters, reset, PPO, clock checks,
    checkpoint readback and logs. Replace only the run identity and protocol.
    """
    src = (ROOT / "scripts/p07/gait.py").read_text(encoding="utf8")
    def section(start, end):
        require(src.count(start) == src.count(end) == 1, "unexpected S7 source")
        return src[src.index(start):src.index(end)]

    body = """def run(out, arm, seed, cfg, run_info, probe):
    import torch
    from torch import nn
    from torch.distributions import Normal
"""
    body += section("    use_bonus=", "    spec = dict(")
    body += """    start = dict(run_info, initial_sha256=initial_weights, optimizer_start=0,
                 initial_state_sha256=digest(q,v), schedule_sha256=digest(plan),
                 distinct_initial_timeouts=int(horizon.unique().numel()), at=now())
    save(out/'start.json',start)
"""
    body += section("    def observe(cmd):", "\nif __name__")
    if probes:
        additions = {
            "                if bool(done.any()):":
                "                if update == 1: probe.decision(q,v,sim.wp.tr,raw,lab,swap,reward,done,boot)",
            "        for _ in range(cfg['epochs']):":
                "        if update == 1: probe.rollout(adv,values)",
            "                norm = nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)":
                "                if update == 1: probe.before(ids,params)",
            "        sim.wp.synchronize()":
                "        if update == 1: probe.finish(params,optimizer)",
        }
        for marker, extra in additions.items():
            require(body.count(marker) == 1, f"probe anchor changed: {marker}")
            body = body.replace(marker, extra + "\n" + marker)
    return body


class FirstUpdate:
    """Capture a diagnostic stream only on request. Timings include probes."""
    def __init__(self, path):
        self.path = path
        self.trace = {}
        self.arrays = {}

    def decision(self, *values):
        for key, val in zip(("q", "v", "force", "raw", "labels", "swap", "reward",
                             "done", "bootstrap"), values, strict=True):
            self.trace.setdefault(key, []).append(val.detach().clone())

    def rollout(self, adv, values):
        import torch
        self.arrays = {k: torch.stack(v) for k, v in self.trace.items()}
        self.arrays.update(adv=adv.reshape(32, 512), returns=values.reshape(32, 512))
        self.trace.clear()

    def before(self, ids, params):
        import torch
        self.trace.setdefault("ids", []).append(ids.detach().clone())
        if "initial" not in self.arrays:
            self.arrays["initial"] = torch.cat([p.detach().flatten() for p in params])
            self.arrays["first_unclipped"] = torch.cat([p.grad.detach().flatten() for p in params])

    def finish(self, params, optimizer):
        import numpy as np
        import torch
        require(len(self.trace["ids"]) == 32, "optimizer probe incomplete")
        self.arrays["ids"] = torch.stack(self.trace["ids"])
        self.arrays["update"] = torch.cat([p.detach().flatten() for p in params]) - self.arrays["initial"]
        for k in ("exp_avg", "exp_avg_sq"):
            self.arrays[k] = torch.cat([optimizer.state[p][k].flatten() for p in params])
        np.savez(self.path, **{k: v.cpu().numpy() for k, v in self.arrays.items()})
        self.trace.clear()
        self.arrays.clear()


def gradient_adapter(solver, kernels, wp, cone, grad, counts):
    """Point selected launch sites of the pinned solver to V3 pure kernels."""
    selected = {}
    if cone:
        selected["_update_gradient_JTCJ_dense"] = "rf_cone"
    if grad:
        selected["_update_gradient_grad"] = "rf_grad"

    def rf_cone(m, d, ctx):
        counts["cone"] += 1
        wp.launch(kernels._kernel(), dim=(d.nworld, m.dof_tri_row.size),
                  inputs=[m.dof_tri_row, m.dof_tri_col, ctx.done, d.nf, d.nl, d.nefc,
                          d.efc.id, d.efc.state, d.efc.D, d.efc.J, ctx.Jaref,
                          m.opt.impratio_invsqrt, d.contact.friction],
                  outputs=[ctx.h], block_dim=128, device=d.qacc.device)

    def rf_grad(m, d, ctx):
        counts["grad"] += 1
        wp.launch_tiled(solver._update_gradient_grad_tiled, dim=d.nworld,
                        inputs=[m.nv, d.qfrc_smooth, d.qfrc_constraint, d.efc.Ma, ctx.done],
                        outputs=[ctx.grad, ctx.grad_dot], block_dim=32)

    tree = ast.parse(inspect.getsource(solver._update_gradient))
    seen = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "launch" and node.args and isinstance(node.args[0], ast.Call)):
            continue
        target = node.args[0].func
        if isinstance(target, ast.Name) and target.id in selected:
            seen.append(target.id)
            replacement = ast.parse(selected[target.id] + "(m,d,ctx)", mode="eval").body
            node.func, node.args, node.keywords = replacement.func, replacement.args, []
    require(sorted(seen) == sorted(selected) and not tree.body[0].decorator_list, "MJWarp launch drift")
    scope = dict(vars(solver), rf_cone=rf_cone, rf_grad=rf_grad)
    exec(compile(tree, "<rf-newton>", "exec"), scope)
    return scope["_update_gradient"]


@contextmanager
def physics(gpu, base, name):
    """One dedicated process. Install numerical hooks before Warp graph capture."""
    from mujoco_warp._src import constraint, solver, types
    from p08 import v3_order, v3_reduce
    require(sha(solver.__file__) == v3_reduce.PIN and sha(constraint.__file__) == v3_order._SOURCE,
            "MJWarp source mismatch")
    order, cone, grad = SOLVERS[name]
    counts = dict(order=0, cone=0, grad=0)
    xml, = base.glob("MCP-RL-w59/**/G1-project-go2.xml")
    ref, = base.glob("MCP-RL-p01-runtime/**/trajectory.npz")
    serialize = gpu.ET.tostring
    def mapped(*a, **kw):
        x = serialize(*a, **kw)
        if isinstance(x, str):
            x = x.replace("/root/autodl-tmp/MCP-RL/work/assets/go2/", str(base / "MCP-RL/work/assets/go2") + "/")
        return x

    make = gpu.make
    def checked_make(n, initial):
        result = make(n, initial)
        m, wm, d = result[:3]
        require((wm.nv, wm.nq, wm.njnt, wm.ngeom, wm.nmaxcondim) == (18, 19, 13, 66, 3)
                and not any((wm.nflex, wm.npair, wm.ntendon, wm.neq, wm.is_sparse,
                             wm.flg_adhesion, wm.flg_surfacevel))
                and wm.opt.cone == types.ConeType.ELLIPTIC and wm.opt.integrator == types.IntegratorType.EULER
                and wm.opt.solver == types.SolverType.NEWTON and wm.dof_tri_row.size == 171
                and (m.geom_condim == 3).all() and d.contact.efc_address.shape[1] >= 3
                and m.opt.iterations == 100 and m.opt.ls_iterations == 50
                and m.opt.tolerance == 1e-8 and d.njmax == 160, "unexpected rigid Go2 solver")
        return result

    assemble, jac = constraint.make_constraint, constraint._efc_contact_jac_dense
    def ordered(m, d):
        before = counts["order"]
        def factory(*a, **kw):
            v3_order._launch(d, True, True)
            counts["order"] += 1
            return jac(*a, **kw)
        with patch.object(constraint, "_efc_contact_jac_dense", factory):
            result = assemble(m, d)
        require(counts["order"] == before + 1, "constraint hook dispatch")
        return result

    with ExitStack() as stack:
        for obj, key, value in [(gpu, "XML", xml), (gpu, "REF", ref), (gpu, "make", checked_make),
                                (gpu.ET, "tostring", mapped)]:
            stack.enter_context(patch.object(obj, key, value))
        if order:
            stack.enter_context(patch.object(constraint, "make_constraint", ordered))
        if cone or grad:
            fn = gradient_adapter(solver, v3_reduce, gpu.wp, cone, grad, counts)
            stack.enter_context(patch.object(solver, "_update_gradient", fn))
        yield counts
        require(tuple(bool(v) for v in counts.values()) == SOLVERS[name], "missing or unexpected hook")


def run(args, cfg, provenance):
    require(os.environ.get("CODEX_HOOK") == "0" and not os.environ.get("W61_SLOTS"),
            "Run independently with CODEX_HOOK=0, outside W61")
    sys.path.insert(0, str(ROOT / "scripts"))
    import torch
    import mujoco
    import mujoco_warp
    import warp
    from p02x import gpu
    from p07 import gait
    from p08.fast_vector import _bonus
    require((mujoco.__version__, mujoco_warp.__version__, warp.__version__) ==
            ("4.0.0", "4.0.0", "1.20.0"), "expected MuJoCo/MJWarp 4.0.0, Warp 1.20.0")
    torch.set_num_threads(1)
    warp.config.quiet = True
    if os.getenv("WARP_CACHE_PATH"):
        warp.config.kernel_cache_dir = os.environ["WARP_CACHE_PATH"]
    out = args.output
    arm = "coupled" if args.arm in ("swap", "peak") else args.arm
    class Rewards(gait.Rewards):
        def compute(self, stopped, xy, swap, terminal):
            return _bonus(super(), args.arm, arm, stopped, xy, swap, terminal)

    body = learner_source(args.probe)
    protocol = dict(project="RoboFidelity", P08_treatment=args.arm, solver=args.solver,
                    updates=args.updates, worlds=512, first_update_probe=args.probe)
    scope = dict(vars(gait), UPDATES=args.updates, PROTOCOL=protocol, Rewards=Rewards)
    exec(compile(body, "<rf-independent-ppo>", "exec"), scope)
    identity = dict(provenance, source=provenance["adapter"],
                    learner_sha256=hashlib.sha256(body.encode()).hexdigest())
    info = dict(id=out.name, seed=args.seed, arm=arm, actual_arm=args.arm, protocol=protocol,
                source_files=identity, driver=identity["adapter"], device=torch.cuda.get_device_name(0),
                torch=str(torch.__version__), cuda=torch.version.cuda, warp=warp.__version__,
                mujoco=mujoco.__version__, mjwarp=mujoco_warp.__version__, xml=cfg["xml_sha256"],
                python=sys.version.split()[0], simulator_snapshot=False)
    probe_path = out / "first_update.npz"
    start = time.perf_counter()
    with physics(gpu, args.assets, args.solver) as counts:
        row = scope["run"](out, arm, args.seed, cfg, info, FirstUpdate(probe_path))
    elapsed = time.perf_counter() - start
    checkpoint = torch.load(out / row["checkpoint"]["name"], map_location="cpu", weights_only=True)
    require(row["policy_decisions"] == args.updates * 16384 and
            row["physics_steps"] == args.updates * 1638400 and
            checkpoint["protocol"] == protocol, "training budget or checkpoint mismatch")
    h = hashlib.sha256()
    for key, tensor in sorted(checkpoint["actor"].items()):
        h.update(key.encode())
        h.update(tensor.contiguous().numpy().tobytes())
    row.update(info, actor_hash=h.hexdigest(), construction_calls=counts, train_wall_s=elapsed,
               progress_sha256=sha(out / "progress.jsonl"), status="trained",
               probe_sha256=sha(probe_path) if args.probe else None)
    gait.save(out / "result.json", row)
    print("RF TRAINED", out.name, h.hexdigest(), counts, round(elapsed, 3), flush=True)
