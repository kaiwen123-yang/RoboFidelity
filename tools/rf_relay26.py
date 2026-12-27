"""One D54 experiment on private selection, protected solves and replenishment with fixed work."""
from __future__ import annotations

from pathlib import Path
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"scripts"), str(ROOT/"tools")]
from tools.rf_pool import read, check, sha, write
from tools.rf_reconcile26 import GPU, score
from tools import rf_exchange26 as calibration, rf_residual26, rf_bridge26, rf_graph26
from robofidelity import checked26, exchange26, graph26, relay26, residual26

EXCHANGE = "71fc94e9d8f716c1175e19bb04e2e36876779033e78fabc6ff79b5441bfc68b0"
LONG = "c0a9dc4e498ac60b1445889c2df868c49744eb0eec7eac787f5e13489182aacd"
IDS = tuple(calibration.TEST)
PARENT = 448
UPDATES = 64
METHODS = {
    # Decision, low physics step in tenths of ms, numerical execution, scheduling.
    "mj02": ("official", 2, "stock", "dynamic"),
    "mj04": ("official", 4, "stock", "dynamic"),
    "mj10": ("official", 10, "stock", "dynamic"),
    "high": ("high", 10, "route", "dynamic"),
    "low": ("low", 10, "route", "dynamic"),
    "periodic": ("periodic", 10, "route", "dynamic"),
    "random": ("random", 10, "route", "dynamic"),
    "physical": ("physical", 10, "route", "dynamic"),
    "event": ("event", 10, "route", "dynamic"),
    "energy": ("energy", 10, "route", "dynamic"),
    "exchange": ("exchange", 10, "route", "dynamic"),
    "noA": ("exchange", 10, "general", "dynamic"),
    "noC": ("exchange", 10, "route", "waves"),
    "random04": ("random", 4, "route", "dynamic"),
    "periodic04": ("periodic", 4, "route", "dynamic"),
    "exchange04": ("exchange", 4, "route", "dynamic"),
}
# Exact replays for order effects, not extra learning seeds. Direct quality is measured once per
# identity and algorithm. If a replay differs, its timing loses eligibility, not the first observation.
REPEAT = ("mj02", "mj04", "periodic", "random", "energy", "exchange", "noA", "noC")
ROUTES = ("original", "packed", "overlap")


def intervals(order, layout, updates):
    check(len(order) == len(set(order)) == 24 and updates > 0 and updates % 2 == 0, "roster")
    a, b, c = (list(order[j:j+8]) for j in range(0, 24, 8))
    if layout == "waves":
        return [(a+b, updates), (c, updates)]
    check(layout == "dynamic", "layout")
    return [(a+b, updates//2), (c+b, updates//2), (c+a[::-1], updates//2)]


def design():
    out = {"compile": dict(kind="build", arch="sm_120", cpu=True)}
    for code in (10, 4):
        out[f"fit-{code}"] = dict(kind="source", code=code, cpu=True,
                                  hold=["../exchange26/lanes-complete.json#plan", "==", EXCHANGE])
        out[f"guard-{code}"] = dict(kind="guard", dt=code/10, needs=["compile"])
        out[f"inject-{code}"] = dict(kind="inject", dt=code/10, needs=[f"guard-{code}"])
        refs = []
        for block in (1, 2):
            for route in ROUTES if block == 1 else ROUTES[::-1]:
                k = f"probe-{code}-{block}-{route}"
                out[k] = dict(kind="probe", dt=code/10, block=block, backend=route, method="event",
                              seeds=list(IDS), ticks=4, needs=[f"guard-{code}"], after=[f"inject-{code}"])
                refs.append(k)
        out[f"route-{code}"] = dict(kind="route", cpu=True, code=code, needs=[f"guard-{code}"],
                                    after=[f"inject-{code}", *refs])
    # This gate exercises every new scheduling/physics combination on the live parent models.
    for arm in ("mj02", "exchange", "noA", "exchange04"):
        rule, code, engine, _ = METHODS[arm]
        needs = [] if rule == "official" else [f"fit-{code}"]
        if engine == "route":
            needs.append(f"route-{code}")
        out["equivalence-"+arm] = dict(kind="identity", label=arm, method=rule, dt=code/10,
                                        backend=engine, updates=4, seeds=list(IDS), needs=needs)
    for direction, methods in ((1, tuple(METHODS)), (2, REPEAT[::-1])):
        for name in methods:
            key = f"d{direction}-{name}"
            rule, code, engine, layout = METHODS[name]
            gates = []
            if rule == "official":
                gates.append("equivalence-mj02")
            elif engine == "general":
                gates.append("equivalence-noA")
            else:
                gates.append(f"route-{code}")
                if rule in exchange26.OUTPUTS:
                    gates.append("equivalence-exchange" if code == 10 else "equivalence-exchange04")
            if rule in exchange26.OUTPUTS:
                gates.append(f"fit-{code}")
            out[key] = dict(kind="train", label=name, direction=direction, method=rule, dt=code/10,
                            backend=engine, layout=layout, updates=UPDATES, seeds=list(IDS), needs=gates)
            if direction == 1:
                out["judge-"+name] = dict(kind="judge", label=name, cpu=False, python="py40",
                                           source=key, seeds=list(IDS), needs=[key])
            else:
                out["compare-"+name] = dict(kind="compare", label=name, cpu=True,
                                             needs=["d1-"+name, key])
    out["compare-layout"] = dict(kind="compare", label="layout", cpu=True, needs=["d1-exchange", "d1-noC"])
    return out


def jobs(root):
    base = root.parent
    for name, h in (("exchange26", EXCHANGE), ("long26", LONG), ("long23", GPU)):
        check(sha(base/name/"plan.json") == h, "upstream "+name)
    ref = read(base/"long23/receipts/b2-tile02.json")
    check(ref["plan"] == GPU and ref["job"]["seeds"] == list(IDS) and ref["verified"], "parents")
    parents = {}
    for seed in IDS:
        path = checkpoint(root, seed)
        parents[str(seed)] = sha(path)
        check(parents[str(seed)] == ref["models"][str(seed)]["ck"][str(PARENT)], "old model")
    jobs = design()
    for item in jobs.values():
        if item["kind"] in ("train", "probe", "identity"):
            item["parents"] = parents
    return jobs


def checkpoint(root, seed):
    return calibration.parent(root, seed)/f"update-{PARENT:06d}.pt"


def frozen_fit(root, code):
    base = root.parent/"exchange26"
    end = read(base/"lanes-complete.json")
    k = f"fit-{PARENT}-{code}"
    check(end["plan"] == sha(base/"plan.json") == EXCHANGE and end["states"][k] == "done",
          "missing calibration")
    path = base/f"receipts/{k}.json"
    row = read(path)
    check(row["plan"] == EXCHANGE and row["eligible"] and row["id"] == k
          and row["parents"] == list(calibration.TRAIN) and row["job"]["code"] == code
          and row["job"]["age"] == PARENT and set(row["parents"]).isdisjoint(IDS), "wrong predictor")
    return row["model"], sha(path)


def route(root, job):
    code = job["code"]
    row = {}
    for k in job["after"]:
        s = read(root/f"state/{k}.json")
        if s["state"] == "done":
            r = read(root/f"receipts/{k}.json")
            check(r["plan"] == sha(root/"plan.json") and r["id"] == k and r["eligible"], "probe identity")
            row[k] = r
    check(all(f"probe-{code}-{b}-original" in row for b in (1, 2)), "no serial baseline")
    tested = {}
    for mode in ROUTES:
        trials = []
        for b in (1, 2):
            k = f"probe-{code}-{b}-{mode}"
            if k not in row:
                continue
            ref = row[f"probe-{code}-{b}-original"]
            trials.append(dict(first=mismatch(ref["trajectory"], row[k]["trajectory"]),
                               ratio=row[k]["loop_s"]/ref["loop_s"], loop_s=row[k]["loop_s"]))
        tested[mode] = trials
    selection = choose_route(tested, f"inject-{code}" in row)
    return dict(eligible=all(not f["first"] for f in tested["original"]) and
                not mismatch(row[f"probe-{code}-1-original"]["trajectory"],
                             row[f"probe-{code}-2-original"]["trajectory"]),
                tested=tested, injected=f"inject-{code}" in row, selected=selection)


def choose_route(tested, injected):
    """Do not use a new replay if the old execution disagreed, or if the saving was marginal."""
    valid = [k for k in ROUTES[1:] if injected and len(tested[k]) == 2 and
             all(not v["first"] and v["ratio"] < .97 for v in tested[k])]
    return min(valid, key=lambda k: sum(r["loop_s"] for r in tested[k])) if valid else "original"


def make(root, dest, job, seeds):
    import torch as t
    from tools import rf_wide as wide
    rule, dt, mode = job["method"], job["dt"], job["backend"]
    code = round(dt*10)
    fit = None
    if rule in exchange26.OUTPUTS:
        record = read(root/f"receipts/fit-{code}.json")
        model, h = frozen_fit(root, code)
        check(h == record["fit"] and record["plan"] == sha(root/"plan.json"), "model changed")
        fit = exchange26.tensor_model(model, "cuda")
    if mode == "route":
        route_info = read(root/f"receipts/route-{code}.json")
        check(route_info["plan"] == sha(root/"plan.json") and route_info["eligible"], "route")
        mode = route_info["selected"]
    arm = job.get("label", rule)
    args = SimpleNamespace(device="cuda", worlds=512, slots=len(seeds), seeds=list(seeds), dt=dt if rule == "official" else .2,
                           arm=arm, tolerance=1e-8, integrator="euler", determinism="constraint", iterations=0,
                           soft_ms=0., stack="4.2.0", allow_slow=False, nconmax=32, reverse_order=False,
                           updates=512, audit_state=True)
    dest.mkdir(parents=True, exist_ok=True)
    if rule == "official":
        p = wide.Pool(args, dest)
        raw_step = p.sim.step
        soft = int(p.sim.mw.OverflowType.ITERATIONS | p.sim.mw.OverflowType.LS_ITERATIONS)
        p.hard = t.zeros((), device=p.device, dtype=t.bool)
        def checked_step(*args):
            raw_step(*args)
            p.hard.logical_or_(((p.sim.over.long() & ~soft) != 0).any())
        p.sim.step = checked_step
    else:
        plant = wide.Plant
        width = len(seeds)*128 if mode == "general" else 128
        with patch.object(wide, "Plant", lambda n, a, dev: plant(width, a, dev)):
            p = wide.Pool(args, dest)
        lib = None if mode == "general" else rf_bridge26.library(root)
        def sim(*inputs):
            return relay26.Relay(*inputs, backend=mode)
        with patch.object(checked26, "Checked", sim):
            p.body = checked26.attach(p, lib, root.parent/"next22/a/step-cpu.npz", "low_first", rule, dt, fit)
    graph26.install(p)
    p.rf_backend = mode
    for i in range(len(seeds)):
        fill(root, p, i, job)
    return p


def fill(root, p, index, job):
    """Install weights, Adam and private sampling clock, with a deliberately fresh episode."""
    import torch as t
    p.fill(index)
    row = p.slot[index]
    seed = row["seed"]
    path = checkpoint(root, seed)
    check(sha(path) == job["parents"][str(seed)], "parent changed")
    cp = t.load(path, map_location="cpu", weights_only=True)
    check(cp["seed"] == seed and cp["initial_sha256"] == row["init"] and
          cp["schedule_sha256"] == row["schedule"] and cp["update"] == PARENT and
          cp["protocol"]["training_worlds"] == 512 and cp["protocol"]["dt_ms"] == .2,
          "parent identity")
    state = cp["optimizer"]["state"]
    check(len(state) == len(p.bank.p) == 17, "optimizer")
    with t.no_grad():
        for j, (name, key) in enumerate(p.bank.kind):
            val = cp[name][key] if key else cp[name]
            check(int(state[j]["step"]) == 32*PARENT and val.shape == p.bank.p[j][index].shape, "clock")
            p.bank.p[j][index].copy_(val)
            p.bank.m[j][index].copy_(state[j]["exp_avg"])
            p.bank.v[j][index].copy_(state[j]["exp_avg_sq"])
        p.bank.step[index] = PARENT*32
        p.gen[index].set_state(cp["cuda_rng"])
    row["update"] = PARENT
    # The historical checkpoint schema uses dt_ms for the parent engine. Keep the actual
    # private tier and the meaning of the restart alongside every weight used by the judge.
    write(row["folder"]/"branch.json", dict(parent=job["parents"][str(seed)], age=PARENT,
          seed=seed, trained_from_scratch=False, initial_simulation="new episodes",
          method=job["method"], dt_ms=job["dt"], solver=p.rf_backend,
          high_ms=.2 if job["method"] != "official" else None,
          roster_duration=32 if job["method"] in relay26.SELECTORS else None))
    if p.prior is not None:
        p.prior[index*p.w:(index+1)*p.w] = True


def step(pool, trace, costs, phases):
    row = rf_graph26.update(pool, range(pool.s))
    if hasattr(pool, "hard"):
        check(not bool(pool.hard), "official overflow or invalid state")
    if isinstance(pool.sim, relay26.Relay):
        records = pool.sim.audit()
        for i, slot in enumerate(pool.slot):
            row["identities"][str(slot["seed"])].update(request=records["request"][i], flags=records["flags"][i])
        costs.append({k: val for k, val in records.items() if k not in ("flags", "request")})
    for k in phases:
        phases[k] += row[k]
    for seed, info in row["identities"].items():
        trace[seed].append(info)
    return row["flags"]


def mismatch(ref, test):
    check(ref.keys() == test.keys(), "identity coverage")
    first = None
    for seed in sorted(ref):
        a, b = ref[seed], test[seed]
        check(len(a) == len(b) > 0, "private ticks")
        for u, (x, y) in enumerate(zip(a, b, strict=True), 1):
            check(x.keys() == y.keys(), "missing comparison")
            for key in sorted(x):
                if x[key] != y[key] and (not first or u < first["step"]):
                    first = dict(seed=seed, step=u, field=key, reference=x[key], actual=y[key])
    return first


def pilot(root, folder, job):
    import torch as t
    t.set_num_threads(1)
    trace = {str(s): [] for s in job["seeds"]}
    costs = []
    phases = dict(rollout_s=0., learn_s=0., audit_s=0.)
    tic = time.perf_counter()
    p = make(root, folder/"probe", job, job["seeds"])
    start = p.sync()
    warnings = sum(step(p, trace, costs, phases) for _ in range(job["ticks"]))
    elapsed = p.sync()-start
    return dict(eligible=True, trajectory=trace, costs=costs, phases=phases, loop_s=elapsed,
                init_s=start-tic, warnings=warnings, peak_torch=t.cuda.max_memory_allocated())

def guard(root, folder, job):
    def kernel(lib, source, n):
        return residual26.Extended(lib, source, n, "strict")
    with patch.object(checked26, "Solver", kernel):
        return rf_bridge26.audit(root, folder, job)


def injection(root, folder, job):
    """Force >128 consecutive hits in each precision, and compare with original padded replay."""
    import torch as t
    from tools.rf_route_mix22 import signature as digest
    t.set_num_threads(1)
    records = {}
    for backend in ROUTES:
        def ctor(*args):
            return relay26.Relay(*args, backend=backend)
        cfg = dict(job, method="event", route="low_first", seeds=list(range(2699201, 2699209)))
        with patch.object(checked26, "Checked", ctor):
            pool = rf_bridge26.make(root, folder/backend, cfg)
        a = pool.sim
        x = t.zeros(pool.n, 12, device=pool.device)
        rows = []
        for hits in (0, 1, 127, 128, 129, 257):
            a.sub.copy_(t.where(t.arange(a.n, device=pool.device) % 4 == 0, 10, a.low).int())
            a.pre = a.sub.clone()
            a.force_ids = [4*i+j for i in range(hits) for j in (0, 1)]
            a.step(x, pool.plan[:, 6], pool.plan[:, 5])
            flags = a.ledger[-1][1]
            check(int(((flags & 16) != 0).sum()) == 2*hits, "forced replay")
            rows.append([digest(v) for v in (a.q, a.v, a.u, a.warm, a.time, a.over, a.pos, a.xy, a.trace, flags)])
        records[backend] = rows
        del a, pool
    return dict(eligible=all(z == records["original"] for z in records.values()), observations=records,
                forced_per_tier=[0, 1, 127, 128, 129, 257])


def summarize_costs(records):
    totals = {}
    if not records:
        return totals
    for k in ("high", "general", "general_actions", "attempts", "replayed", "warnings", "selector_ms", "both"):
        totals[k] = sum(x[k] for x in records)
    totals["reasons"] = {b: sum(x["reasons"][b] for x in records) for b in records[0]["reasons"]}
    totals["tier"] = {}
    for k in records[0]["tier"]:
        vals = [x["tier"][k] for x in records]
        totals["tier"][k] = {f: sum(v[f] for v in vals) for f in ("requested", "trigger", "launches")}
        totals["tier"][k]["maximum"] = max(v["peak"] for v in vals)
    return totals


def train(root, folder, job):
    import gc
    import torch as t
    t.set_num_threads(1)
    seeds, updates = job["seeds"], job["updates"]
    check(updates in (4, UPDATES) and len(seeds) == 24, "budget")
    dest = folder/"policies"
    trace = {str(s): [] for s in seeds}
    phases = dict(rollout_s=0., learn_s=0., audit_s=0.)
    costs, times, done, save_stats = [], [], {}, {}
    warnings, initialize = 0, 0.
    started = time.time()
    tic = time.perf_counter()
    layout = job["layout"]
    schedule = intervals(seeds, layout, updates)
    disk = folder/"departure.pt"
    for j, (order, count) in enumerate(schedule):
        if j == 0 or layout == "waves":
            init = time.perf_counter()
            p = make(root, dest, job, order)
            initialize += p.sync()-init
        elif j == 1:
            # Eight independent jobs pause. The other eight are not copied, advanced or reseeded.
            begin = p.sync()
            snap = {p.slot[i]["seed"]: graph26.take(p, i) for i in range(8)}
            slots = {p.slot[i]["seed"]: dict(p.slot[i]) for i in range(8)}
            t.save(snap, disk)
            del snap
            save_stats.update(written=sha(disk), bytes=disk.stat().st_size, write_s=p.sync()-begin)
            begin = p.sync()
            p.line = order[:8]
            for i in range(8):
                fill(root, p, i, job)
            save_stats["fill_s"] = p.sync()-begin
        else:
            begin = p.sync()
            check(sha(disk) == save_stats["written"], "pause file")
            bank = t.load(disk, map_location="cpu", weights_only=True)
            check(set(bank) == set(slots) == set(order[8:]), "restored roster")
            for i, s in enumerate(order[8:], 8):
                p.slot[i] = slots[s]
                graph26.restore(p, i, bank[s])
            save_stats["read_s"] = p.sync()-begin
            del bank, slots
        check([r["seed"] for r in p.slot] == order and not p.line, "identity order")
        for k in range(count):
            warnings += step(p, trace, costs, phases)
            if (k+1) % 8 == 0 or k+1 == count:
                print(job["label"], layout, j, k+1, count, round(time.perf_counter()-tic, 2), warnings, flush=True)
        for i, sl in enumerate(p.slot):
            s = sl["seed"]
            check(sl["update"] == PARENT+len(trace[str(s)]), "local clock")
            if sl["update"] == PARENT + updates:
                check(str(s) not in done, "repeat exit")
                ck = p.checkpoint(i)
                check(sha(dest/str(s)/ck["name"]) == ck["sha256"], "saved model")
                done[str(s)] = dict(checkpoint=ck, branch=sha(dest/str(s)/"branch.json"), returned=p.sync()-tic)
        times.append(dict(ids=order, updates=count, elapsed_s=p.sync()-tic))
        backend = p.rf_backend
        if layout == "waves":
            del p
            gc.collect()
    t.cuda.synchronize()
    inside = time.perf_counter()-tic
    check(set(done) == set(trace) and all(len(x) == updates for x in trace.values()), "private budget")
    check(sum(len(ids)*n for ids, n in schedule) == len(seeds)*updates, "total updates")
    cost = summarize_costs(costs)
    work = len(seeds)*updates*512*32
    if cost:
        rule = job["method"]
        high = work if rule == "high" else 0 if rule == "low" else work//4
        check(cost["high"] == high, "high budget")
        plain = high*100 + (work-high)*round(20/job["dt"])
        check((cost["replayed"] if backend == "general" else cost["attempts"]) == plain, "step count")
    path = folder/"trace.json"
    write(path, dict(trajectory=trace, costs=costs))
    return dict(eligible=True, trace=sha(path), costs=cost, started_training=started, inside_s=inside,
                initialized_s=initialize, phases=phases, phases_elapsed=times, transfer=save_stats,
                warnings=warnings, outputs=done, decisions=work, backend=backend,
                peak_torch_bytes=t.cuda.max_memory_allocated(),
                scope="Common 448 weights and optimizer, new episodes, private noise. The earlier 448 updates are uncharged. Not from scratch.")


def tracefile(folder, entry):
    path = folder/"trace.json"
    check(sha(path) == entry["trace"], "trace evidence")
    return read(path)["trajectory"]


def compare_runs(f1, x, f2, y):
    check(x["decisions"] == y["decisions"], "equal work")
    first = mismatch(tracefile(f1, x), tracefile(f2, y))
    actors = []
    states = []
    for s, v in x["outputs"].items():
        a = v["checkpoint"]
        b = y["outputs"][s]["checkpoint"]
        if a["actor"] != b["actor"]:
            actors.append(s)
        if a["identity"] != b["identity"]:
            states.append(s)
    return dict(eligible=not (first or actors or states), first=first, actor_changed=actors,
                state_changed=states, inside_pair_s=[x["inside_s"], y["inside_s"]])


def identity(root, folder, job):
    measured = {}
    for layout in ("waves", "dynamic"):
        dest = folder/layout
        dest.mkdir()
        measured[layout] = train(root, dest, dict(job, layout=layout))
        write(dest/"training.json", measured[layout])
    return compare_runs(folder/"waves", measured["waves"], folder/"dynamic", measured["dynamic"])


def anchor(root):
    """Original E12 at the common parent. It is a starting condition, not a new timed return."""
    base = root.parent/"long23"
    rows = {}
    for i in range(3):
        key = f"b2-tile02-e448-{i}"
        item = read(base/f"receipts/{key}.json")
        check(item["plan"] == GPU and item["id"] == key and item["verified"] and
              item["score"] == sha(base/f"eval/{key}.json") and
              item["raw"] == sha(base/f"eval/{key}-rows.json"), "anchor evidence")
        for row in item["rows"]:
            s = row["seed"]
            check(s not in rows and row["update"] == PARENT and row["checkpoint"] == sha(checkpoint(root, s)),
                  "parent coverage")
            rows[s] = score(row)
    check(set(rows) == set(IDS), "incomplete anchor")
    return rows


def judge(root, folder, job):
    """Use the validated E12 arithmetic. Charge the whole independent process and all cases."""
    from tools import rf_e26, rf_long26, rf_wide_eval, rf_worker23
    name = job["source"]
    tr = read(root/f"receipts/{name}.json")
    run = root/"runs"/name/"policies"
    pairs = [(s, 512) for s in job["seeds"]]
    for s, u in pairs:
        meta = tr["outputs"][str(s)]["checkpoint"]
        check(sha(run/str(s)/"branch.json") == tr["outputs"][str(s)]["branch"], "branch identity")
        check(meta["name"] == f"update-{u:06d}.pt" and sha(run/str(s)/meta["name"]) == meta["sha256"],
              "actor binding")
    mode = rf_long26.evaluation_mode(root)
    rows, audits = [], []
    width = 8 if mode == "prior8" else 24
    tic = time.perf_counter()
    for i in range(0, 24, width):
        out = folder/f"scores-{i}.json"
        group = pairs[i:i+width]
        if width == 8:
            rf_wide_eval.main(SimpleNamespace(run=run, out=out, pairs=group, tmp="/dev/shm", cross_check=False))
        else:
            # Only the checkpoint loader changes. The ordinary loader expects 512 lines of
            # progress for a scratch run. This trial has a further 64 updates, all in trace.json.
            with patch.object(rf_worker23, "policies", rf_wide_eval.policies):
                rf_e26.process(run, out, group, mode)
        result = read(out)
        raw = out.with_name(out.stem+"-rows.json")
        check(sha(raw) == result["raw"] and result["mjwarp"] == "4.0.0" and
              result["physics_ms"] == .2 and result["judge"] == rf_wide_eval.PIN, "judge settings")
        records = read(raw)
        check(records["physics_steps"] == width*1152*60000 and
              rf_wide_eval.reduce(records) == result["rows"], "reduction")
        for r in result["rows"]:
            score(r)
            expected = tr["outputs"][str(r["seed"])]["checkpoint"]
            check(r["actor"] == expected["actor"] and r["checkpoint"] == expected["sha256"], "weight")
        rows.extend(result["rows"])
        audits.append(dict(sha256=sha(out), raw=sha(raw), loop_s=result["loop_s"], seconds=time.perf_counter()-tic))
    check(sorted((r["seed"], r["update"]) for r in rows) == pairs, "complete external exam")
    old = anchor(root)
    return dict(eligible=True, rows=rows, summaries=audits, mode=mode, elapsed_s=time.perf_counter()-tic,
                anchor_pass=sorted(s for s, ok in old.items() if ok),
                both=sorted(r["seed"] for r in rows if old[r["seed"]] and r["qualified"]),
                returned_s=time.time()-tr["started_training"],
                scope="One 512 endpoint only. No consecutive confirmations, no B3 delivery ratio.")


def measure(root, folder, job):
    kind = job["kind"]
    if kind == "build":
        return rf_residual26.compile_unit(folder, job["arch"])
    if kind == "source":
        model, h = frozen_fit(root, job["code"])
        check(tuple(model["columns"]) == exchange26.OUTPUTS, "ranking")
        return dict(eligible=True, fit=h, calibration=EXCHANGE)
    if kind == "guard":
        return guard(root, folder, job)
    if kind == "inject":
        return injection(root, folder, job)
    if kind == "probe":
        return pilot(root, folder, job)
    if kind == "route":
        return route(root, job)
    if kind == "identity":
        return identity(root, folder, job)
    if kind == "train":
        return train(root, folder, job)
    if kind == "judge":
        return judge(root, folder, job)
    check(kind == "compare", "job")
    a, b = job["needs"]
    return compare_runs(root/"runs"/a, read(root/f"receipts/{a}.json"),
                        root/"runs"/b, read(root/f"receipts/{b}.json"))
