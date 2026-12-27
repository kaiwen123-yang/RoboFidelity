"""Audit private mixed-precision plans, including numerical drift and the real price of fallback."""
from __future__ import annotations

import time
from unittest.mock import patch

from robofidelity import relay26, router27
from tools import rf_relay26 as relay, rf_bridge26 as bridge, rf_residual26 as residual
from tools.rf_pool import check, read, sha

AFTER = "df63a0edb4aa07d6b4aef7e512be25108997efefa3a06ad1d0d9254a3d0d2b82"
MODES = ("strict-small", "strict-two", "seven-small", "seven-two", "general")
TICKS = 12
GRID = (0, 1, 127, 128, 129, 511, 512, 513, 769)
LIMIT = dict(position_m=.001, speed_mps=.05, force_N=5., fraction=.01)


def design():
    out = {
        "compile": dict(kind="build", cpu=True, arch="sm_120"),
        "native": dict(kind="reference", cpu=True, python="py40"),
        "fit-10": dict(kind="source", code=10, cpu=True),
        "guard": dict(kind="guard", dt=1., needs=["compile"]),
    }
    for label in MODES[:-1]:
        out["check-"+label] = dict(kind="physics", version=label, dt=1., needs=["native","guard"])
    for b in (1, 2):
        for label in MODES if b == 1 else MODES[::-1]:
            deps = ["fit-10"]
            if label != "general":
                deps.append("check-"+label)
            out[f"probe-{b}-{label}"] = dict(kind="probe", method="energy", dt=1., seeds=list(relay.IDS),
                                              block=b, version=label, ticks=TICKS, needs=deps,
                                              backend="general" if label == "general" else "overlap")
    out["selection"] = dict(kind="selection", cpu=True, after=list(out), needs=["guard", "fit-10"])
    for label in ("strict", "seven"):
        out["restore-"+label] = dict(kind="identity", family=label, dt=1., method="energy", label=label,
                                     backend="overlap", seeds=list(relay.IDS), updates=4, needs=["selection"])
    return out


def jobs(root):
    check(sha(root.parent/"palm27/plan.json") == AFTER, "device order")
    original = relay.jobs(root)
    out = design()
    for x in out.values():
        if x["kind"] in ("probe", "identity"):
            x["parents"] = original["d1-energy"]["parents"]
    check(sha(root.parent/"next22/a/step-cpu.npz") == bridge.STATE, "test states")
    return out


def timing_conflicts(lane, data):
    """Do not use the last solved contact force as a quadrature rule for physical impulse."""
    import numpy as np
    from p03.e11_signal import TH
    mj = lane.mj
    bank = {}
    for sub in (40,20,10,5,2):
        model, count, _ = lane.physics(2./sub, tolerance=1.e-10, engine=True)
        check(count == sub, "substeps")
        d, probe = mj.MjData(model), mj.MjData(model)
        xyz, end, avg = [np.empty((10,192,4)) for _ in range(3)]
        w = np.zeros(6)
        feet = {int(g):j for j,g in enumerate(lane.FEET)}
        def load(z):
            value = np.zeros(4)
            for k in range(z.ncon):
                g1, g2 = map(int, z.contact[k].geom)
                if g1 not in feet and g2 not in feet:
                    continue
                mj.mj_contactForce(model, z, k, w)
                f = z.contact[k].frame
                normal = w[0]*f[2]+w[1]*f[5]+w[2]*f[8]
                if g2 in feet:
                    value[feet[g2]] += normal
                else:
                    value[feet[g1]] -= normal
            return value
        for i in range(192):
            mj.mj_resetData(model, d)
            d.qpos[:] = data["q"][i]
            d.qvel[:] = data["v"][i]
            d.qacc_warmstart[:] = data["warm"][i]
            d.ctrl[:] = data["applied"][i]
            d.xfrc_applied[lane.TRUNK,2] = -data["down"][i]
            for tick in range(10):
                total = np.zeros(4)
                for _ in range(sub):
                    mj.mj_step(model, d)
                    last = load(d)
                    total += last
                xyz[tick,i] = last
                avg[tick,i] = total/sub
                # Forward query in a separate work area. Never feed it back to the simulation.
                mj.mj_resetData(model, probe)
                for field in ("qpos", "qvel", "qacc_warmstart", "ctrl", "xfrc_applied"):
                    getattr(probe,field)[:] = getattr(d,field)
                probe.time = d.time
                mj.mj_forward(model, probe)
                end[tick,i] = load(probe)
                check(not any(q.number for s in (d,probe) for q in s.warning), "reference warning")
        if f"{sub}-load" in data:
            check(np.array_equal(xyz.astype("f4"), data[f"{sub}-load"]), "C vs native last force")
        for k, v in (("last",xyz), ("endpoint",end), ("average",avg)):
            check(np.isfinite(v).all(), "non-finite load")
            data[f"timing-{sub}-{k}"] = v
        bank[sub] = (xyz,end,avg)
    def disagreement(x,y):
        diff = np.abs(x-y)
        return dict(support_flips=int(((x >= TH) != (y >= TH)).sum()), off_flips=int(((x < 1.) != (y < 1.)).sum()),
                    MAE_N=float(diff.mean()), max_N=float(diff.max()))
    result = {}
    for k, dt in bank.items():
        gap = (.002*abs(dt[2].sum(0)-bank[40][2].sum(0))).max(axis=1)
        result[str(k)] = dict(last=disagreement(dt[0], bank[40][0]), endpoint=disagreement(dt[1], bank[40][1]),
                              average=disagreement(dt[2],bank[40][2]), phase=disagreement(dt[0],dt[1]),
                              impulse_Ns=np.quantile(gap, [.5,.99,1.]).tolist())
    return dict(vs_sub40=result, threshold_N=float(TH), force_bits=10*192*4, distinct_sources=16)


def reference(root, folder):
    import numpy as np
    from tools import rf_cpu_lane as lane
    lane.bind(root.parent/"next22/lib")
    state = root.parent/"next22/a/step-cpu.npz"
    check(sha(state) == bridge.STATE, "reference input")
    with np.load(state, allow_pickle=False) as z:
        data = {k: z[k].astype("f4") for k in ("q", "v", "warm", "ctrl", "down")}
    t = lane.t
    act = ((t.from_numpy(data["ctrl"])-lane.Q0[7:])/lane.SCALE).clamp(-1, 1)
    ctrl = (lane.Q0[7:]+lane.SCALE*act).clamp(lane.LO, lane.HI)
    data.update(action=act.numpy(), applied=ctrl.numpy())
    check(act.shape == (192, 12), "fixture size")
    for code, ms in ((10, .2), (2, 1.), (20, .1)):
        plant = lane.Plant(len(act))
        for i, d in enumerate(plant.ds):
            d.qpos[:] = data["q"][i]
            d.qvel[:] = data["v"][i]
            d.qacc_warmstart[:] = data["warm"][i]
        how = lane.physics(ms, tolerance=1.e-10, engine=True)
        plant.act(how, data["applied"], data["down"])
        check(not plant.warnings() and int(plant.count[1]) == len(act)*10*code, "native step")
        for k, value in (("q", plant.q), ("v", plant.v), ("load", plant.fz)):
            data[f"{code}-{k}"] = value.copy()
    readout = timing_conflicts(lane, data)
    path = folder/"reference.npz"
    np.savez_compressed(path, **data)
    return dict(eligible=True, sha256=sha(path), source=bridge.STATE, states=192, readout=readout,
                seconds_per_action=.02, max_reconstruction=float(np.max(np.abs(data["applied"]-data["ctrl"]))))


def router(label):
    name, size = label.split("-")
    def route(*args, **kwargs):
        return router27.Router(*args, setting=name, profile=size, **kwargs)
    return route


def construct(root, dest, job, seeds, label):
    if label == "general":
        return relay.make(root, dest, job, seeds)
    check(label in MODES, "implementation")
    with patch.object(relay26, "Relay", router(label)):
        return relay.make(root, dest, job, seeds)


def distance(q, v, load, reference, sub, jlo, jhi, threshold):
    import numpy as np
    xyz, vel, force = (reference[f"{sub}-{k}"] for k in ("q", "v", "load"))
    def terminal(x):
        up = 1.-2*(x[:, 4]**2+x[:, 5]**2)
        return (x[:, 2] < .12) | (up < .36) | ((x[:, 7:] < jlo) | (x[:, 7:] > jhi)).any(axis=1)
    def report(value):
        check(np.isfinite(value).all(), "invalid discrepancy")
        return [float(x) for x in np.quantile(value, [.5,.99,1.])]
    return dict(position_m=report(np.linalg.norm(q[:, :3]-xyz[:, :3], axis=1)),
                speed_mps=report(np.linalg.norm(v[:, :3]-vel[:, :3], axis=1)),
                joint_rad=report(np.abs(q[:, 7:]-xyz[:, 7:]).max(axis=1)),
                force_N=report(np.abs(load-force).max(axis=(0,2))),
                fraction=float(np.mean((load >= threshold) != (force >= threshold))),
                termination=int(np.count_nonzero(terminal(q) != terminal(xyz))))


def admissible(gap, baseline):
    for sub in ("10", "2"):
        val, ref = gap[sub], baseline[sub]
        if val["termination"] or val["fraction"] > ref["fraction"]+LIMIT["fraction"]:
            return False
        for k in ("position_m", "speed_mps", "force_N"):
            if val[k][1] > ref[k][1]+LIMIT[k]:
                return False
    return True


def physics(root, folder, job):
    import numpy as np
    import torch as t
    from p03.e11_signal import TH
    from tools.rf_route_mix22 import signature
    t.set_num_threads(1)
    path = root/"runs/native/reference.npz"
    check(sha(path) == read(root/"receipts/native.json")["sha256"], "reference")
    with np.load(path, allow_pickle=False) as z:
        ref = dict(z)
    label = job["version"]
    spec = dict(method="event", dt=1., route="low_first", seeds=list(range(2709901,2709909)))
    def make(route):
        def cfg(*args):
            return router(route)(*args, backend="overlap")
        with patch.object(bridge.checked26, "Checked", cfg):
            return bridge.make(root, folder/route, spec)
    results = {}
    # Reinitialize each comparison from identical complete action inputs.
    for version in dict.fromkeys(("strict-small", label.split("-")[0]+"-small", label)):
        p = make(version)
        a = p.sim
        ids = t.arange(a.n, device=p.device)
        index = ids//4 % 192
        lookup = lambda k: t.as_tensor(ref[k], device=p.device)[index].contiguous()
        action, bias, down = lookup("action"), t.zeros(a.n, device=p.device), lookup("down")
        def run(n):
            a.q.copy_(lookup("q"))
            a.v.copy_(lookup("v"))
            a.warm.copy_(lookup("warm"))
            a.time.zero_()
            a.sub.copy_(t.where(ids % 4 == 0, 10, 2).int())
            a.pre = a.sub.clone()
            a.force_ids = [4*i+j for i in range(n) for j in (0,1)]
            a.step(action, bias, down)
            check(t.equal(a.u, lookup("applied")), "control discrepancy")
            flags = a.ledger[-1][1]
            check(int(((flags & 16) != 0).sum()) == 2*n, "fault request lost")
            return [signature(v) for v in (a.q, a.v, a.u, a.warm, a.time, a.over, a.pos, a.xy, a.trace, flags)]
        digest = run(0)
        repeat = run(0)
        gaps, half = {}, {}
        for sub, offset in (("10",0), ("2",1)):
            sl = slice(offset, 4*192, 4)
            args = (a.q[sl].cpu().numpy(), a.v[sl].cpu().numpy(), a.trace[:, sl].cpu().numpy(), ref)
            extra = (a.jlo.cpu().numpy(), a.jhi.cpu().numpy(), float(TH))
            gaps[sub] = distance(*args, sub, *extra)
            half[sub] = distance(*args, "20", *extra)
        main_flags = a.ledger[-1][1]
        count = int((main_flags != 0).sum())
        forced = [run(hits) for hits in GRID[1:]]
        results[version] = dict(digest=digest, repeat=repeat == digest, forced=forced, fallback=count,
                                same_step=gaps, half_step=half, warning_actions=int((a.over != 0).sum()))
    target = results[label]
    base = results[label.split("-")[0]+"-small"]
    prior = results["strict-small"]
    exact = target["forced"] == base["forced"] and target["digest"] == base["digest"]
    ok = all(x["repeat"] for x in results.values()) and exact and admissible(target["same_step"], prior["same_step"])
    return dict(eligible=bool(ok), records=results, same_profile=exact, grid=list(GRID), limits=LIMIT,
                scope="192 distinct action states. Median, p99, maximum. CPU 4.0.0 at matched dt and 0.1 ms.")


def probe(root, folder, job):
    import torch as t
    t.set_num_threads(1)
    tic = time.perf_counter()
    version = job["version"]
    p = construct(root, folder/"probe", job, job["seeds"], version)
    init = p.sync()
    costs, trajectory = [], {str(s): [] for s in job["seeds"]}
    phases = dict(rollout_s=0., learn_s=0., audit_s=0.)
    warnings = 0
    for i in range(job["ticks"]):
        warnings += relay.step(p, trajectory, costs, phases)
        print(version, i+1, costs[-1]["general"], round(p.sync()-init, 3), flush=True)
    sec = p.sync()-init
    check(sum(z["high"] for z in costs) == 128*32*TICKS*24 and len(costs) == TICKS, "budget")
    return dict(eligible=True, phases=phases, trajectory=trajectory, costs=costs,
                warnings=warnings, inside_s=p.sync()-tic, init_s=init-tic, loop_s=sec,
                peak_torch=t.cuda.max_memory_allocated())


def choose(rows):
    """Use the same fixed temporal order controls for each setting. Preserve a loss as a loss."""
    stats = {}
    for version in MODES:
        vals = [rows.get(f"probe-{b}-{version}") for b in (1,2)]
        if any(x is None for x in vals):
            continue
        first = relay.mismatch(vals[0]["trajectory"], vals[1]["trajectory"])
        vs_small = []
        if version.endswith("two"):
            key = version.split("-")[0]+"-small"
            for b, row in enumerate(vals, 1):
                comparator = rows.get(f"probe-{b}-{key}")
                vs_small.append(relay.mismatch(comparator["trajectory"], row["trajectory"]) if comparator
                                else dict(missing=key))
        stats[version] = dict(same=not first and not any(vs_small), repeat=first, versus_small=vs_small,
                              loop_s=[x["loop_s"] for x in vals], inside_s=[x["inside_s"] for x in vals])
    selected = {}
    for family in router27.NUMERICS:
        baseline, alternate = family+"-small", family+"-two"
        if baseline not in stats or not stats[baseline]["same"]:
            continue
        win = alternate in stats and stats[alternate]["same"] and all(
            x < .97*y for x, y in zip(stats[alternate]["loop_s"], stats[baseline]["loop_s"], strict=True))
        selected[family] = alternate if win else baseline
    direct = {}
    if "general" in stats and stats["general"]["same"]:
        for k, v in selected.items():
            direct[k] = [x/y for x, y in zip(stats[v]["loop_s"], stats["general"]["loop_s"], strict=True)]
    return dict(eligible="strict" in selected, selected=selected, tests=stats, over_general=direct)


def measure(root, folder, job):
    kind = job["kind"]
    if kind == "build":
        return residual.compile_unit(folder, job["arch"])
    if kind == "reference":
        return reference(root, folder)
    if kind in ("source", "guard"):
        return relay.measure(root, folder, job)
    if kind == "physics":
        return physics(root, folder, job)
    if kind == "probe":
        return probe(root, folder, job)
    if kind == "selection":
        rows = {}
        for k in job["after"]:
            if k.startswith("probe-") and read(root/f"state/{k}.json")["state"] == "done":
                x = read(root/f"receipts/{k}.json")
                check(x["id"] == k and x["plan"] == sha(root/"plan.json") and x["eligible"], "row")
                rows[k] = x
        return choose(rows)
    check(kind == "identity", "task")
    version = read(root/"receipts/selection.json")["selected"].get(job["family"])
    if version is None:
        return dict(eligible=False, reason="no admissible route")
    # The step logger uses isinstance. Only patch the constructor during instantiation.
    original = relay.make
    def setup(root, dest, j, seeds):
        with patch.object(relay26, "Relay", router(version)):
            return original(root, dest, j, seeds)
    with patch.object(relay, "make", setup):
        out = relay.identity(root, folder, job)
    return dict(out, selected=version)
