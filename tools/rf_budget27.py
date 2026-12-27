"""Calibrate the cost of complete private rosters and test the joined solver on real PPO."""
from __future__ import annotations

from pathlib import Path
import itertools
import shutil
import statistics
import time
from unittest.mock import patch

from robofidelity import budget27 as budget, relay26, router27, graph26
from tools import rf_relay26 as relay, rf_history27 as history, rf_bridge26 as bridge
from tools.rf_pool import check, read, sha, write
from tools.rf_reconcile26 import GPU, STEPS, signature

ROOT = Path(__file__).resolve().parents[1]
ANCHOR = "2c5dad90ad98bf47c9272401721a12a2ec1da9645355d8aea4cf62df2fe25851"
ROUTE = "3b7f9a5b7571ae1a57a3caa7465225c572c93d6620762ed2a0474aa4b19b7574"
HISTORY = "8a27e37ea8bfb1d364848f3d299b423d2e822a2aa33edd92e4baa3600aa49f41"
SAMPLES = (0, 3, 5, 7, 9, 11)
PILOT = ("priced", "fixed", "random", "event", "periodic", "noA", "waves", "direct", "stock")
METHOD = {k: "priced" if k in ("noA", "waves", "direct") else k for k in PILOT}
WIDTH = {k: "dynamic" for k in PILOT} | {"direct": "direct", "waves": "waves"}


def jobs(root):
    for name, h in (("history27", HISTORY), ("route27", ROUTE), ("anchor27", ANCHOR), ("long23", GPU)):
        check(sha(root.parent/name/"plan.json") == h, "upstream "+name)
    return design(read(root.parent/"long23/receipts/b1-tile02.json")["models"])


def design(records):
    d = {
        "compile": dict(kind="kernel", cpu=True, hold=["../route27/lanes-complete.json#plan", "==", ROUTE]),
        "models": dict(kind="source", cpu=True, hold=["../history27/lanes-complete.json#plan", "==", HISTORY]),
    }
    prices = []
    for age in budget.AGES:
        k = f"price-{age}"
        d[k] = dict(kind="price", age=age, seeds=list(history.TRAIN),
                    parents={str(s): records[str(s)]["ck"][str(age)] for s in history.TRAIN},
                    dt=1., needs=["compile", "models"])
        prices.append(k)
    d["table"] = dict(kind="table", cpu=True, needs=prices)
    for name in ("priced", "noA"):
        d["verify-"+name] = dict(kind="verify", arm=name, updates=4, needs=["table"],
                                seeds=list(relay.IDS))
    prior = None
    for block, sequence in ((1, PILOT), (2, PILOT[::-1])):
        for arm in sequence:
            k = f"short-{block}-{arm}"
            need = [] if arm == "stock" else ["compile"] if arm == "periodic" else [
                "verify-noA" if arm == "noA" else "verify-priced"]
            d[k] = dict(kind="pilot", block=block, arm=arm, updates=12, seeds=list(relay.IDS),
                        needs=need, after=[prior] if prior else ["verify-priced", "verify-noA"])
            prior = k
    d["admission"] = dict(kind="admission", cpu=True, after=list(d))
    return d


def version(root):
    top = root.parent/"route27"
    end = read(top/"lanes-complete.json")
    check(sha(top/"plan.json") == end["plan"] == ROUTE and end["states"]["guard"] == "done", "route contract")
    def accepted(k):
        r = read(top/f"receipts/{k}.json")
        check(end["states"][k] == "done" and r["id"] == k and r["plan"] == ROUTE and r["eligible"],
              "not an accepted implementation")
        return r
    picked = accepted("selection")
    ok = {}
    for family, mode in picked["selected"].items():
        if end["states"]["restore-"+family] != "done":
            continue
        check(accepted("restore-"+family)["selected"] == mode, "restore route")
        accepted("check-"+mode)
        ok[family] = mode
    check("strict" in ok, "no reproducible solver")
    selection = ok["strict"]
    if "seven" in ok:
        cheap = picked["tests"][ok["seven"]]["loop_s"]
        base = picked["tests"][selection]["loop_s"]
        if all(x < .97*y for x,y in zip(cheap, base, strict=True)):
            selection = ok["seven"]
    return selection


def kernel(root, folder):
    prev = root.parent/"route27"
    route = version(root)
    lib = bridge.library(prev)
    copy = folder/"guarded.so"
    shutil.copyfile(lib, copy)
    check(sha(lib) == sha(copy), "kernel transfer")
    for k, h in read(prev/"receipts/compile.json")["generation"].items():
        check(sha(prev/"runs/compile"/k) == h, "frozen implementation")
    return dict(eligible=True, binary=sha(lib), route=route, origin=ROUTE,
                numerical=router27.NUMERICS[route.split("-")[0]])


def models(root):
    source = root.parent/"history27"
    end = read(source/"lanes-complete.json")
    check(end["plan"] == HISTORY == sha(source/"plan.json"), "history")
    fits, prior, transfer = {}, [], {}
    for age in budget.AGES:
        k = f"fit-{age}"
        f = source/f"receipts/{k}.json"
        r = read(f)
        check(end["states"][k] == "done" and r["plan"] == HISTORY and r["parents"] == list(history.TRAIN)
              and r["eligible"] and r["job"]["age"] == age, "calibration")
        check(set(r["parents"]).isdisjoint(relay.IDS), "fitting overlap")
        fits[age] = dict(model=r["model"], source=sha(f), costs=[1.,1.,1.], price=0.)
        prior.extend([r, *(read(source/f"receipts/{n}.json") for n in r["job"]["needs"])])
        vals = []
        for s in history.VALID:
            n = f"hold-{age}-{s}"
            if end["states"][n] != "done":
                continue
            q = read(source/f"receipts/{n}.json")
            check(q["fit"] == sha(f) and q["plan"] == HISTORY and q["job"]["seed"] == s, "validation identity")
            rows = [z["coverage"]["energy"] for z in q["windows"]]
            vals.append(statistics.mean(x["energy"]-x["random"] for x in rows))
        transfer[age] = vals
    return dict(eligible=all(len(v) == 8 for v in transfer.values()), data=fits, held_signal=transfer,
                origin=HISTORY, calibration_process_s=sum(r["seconds"] for r in prior),
                calibration_span_s=max(r["ended"] for r in prior)-min(r["started"] for r in prior))


def decode(row):
    return {int(k): v for k,v in row["data"].items()}


def make(root, folder, job, order, *, route, table, parent=0):
    """Use one private allocator for calibration, timing and training. No parent in scratch mode."""
    arm = job["arm"]
    rule = METHOD.get(arm, arm)
    seeds = list(order)
    cfg = dict(job, method="official" if arm == "stock" else rule, dt=.2 if arm == "stock" else 1.,
               backend="stock" if arm == "stock" else "general" if arm == "noA" else "overlap", label=arm)
    def create(*args, backend):
        if arm == "noA":
            check(backend == "general", "general")
            return budget.General(*args, models=table)
        numerical, profile = route.split("-")
        if arm == "periodic":
            return router27.Router(*args, backend=backend, setting=numerical, profile=profile)
        return budget.Demand(*args, backend=backend, setting=numerical, profile=profile, models=table)
    with patch.object(relay26, "Relay", create), patch.object(relay, "PARENT", parent):
        if parent:
            return relay.make(root, folder, cfg, seeds)
        with patch.object(relay, "fill", new_seed):
            return relay.make(root, folder, cfg, seeds)


def new_seed(root, p, i, cfg):
    p.fill(i)
    if p.prior is not None:
        p.prior[i*p.w:(i+1)*p.w] = True


def calibrate(root, folder, job):
    """Counterfactual rollout costs on 16 private training identities. Freeze weights for 384 actions."""
    import torch as t
    from tools.rf_tile22 import fingerprint
    t.set_num_threads(1)
    age = job["age"]
    route = read(root/"receipts/compile.json")["route"]
    table = decode(read(root/"receipts/models.json"))
    p = make(root, folder/"pilot", dict(job, arm="128"), job["seeds"], route=route, table=table, parent=age)
    check([x["seed"] for x in p.slot] == list(history.TRAIN), "calibration identities")
    # A fresh episode has no preceding bootstrap observation.
    p.boot_obs = t.zeros(p.n, 45, device=p.device)
    p.prior = t.ones(p.n, device=p.device, dtype=t.bool)
    prices, values, rows = {k: [] for k in budget.OPTIONS}, [], []
    orders = list(itertools.permutations(budget.OPTIONS))
    def sample(k):
        p.sim.method = str(k)
        tic = p.sync()
        data = p.rollout()
        elapsed = p.sync()-tic
        info = p.sim.audit()
        check(info["ages"] == [age]*16 and info["high"] == k*16*32, "calibration clock")
        return data, info, elapsed
    for tick in range(12):
        if tick in SAMPLES:
            initial = [graph26.take(p,i) for i in range(16)]
            compare = {}
            details = []
            gains = None
            perm = orders[SAMPLES.index(tick)]
            for k in (*perm, *perm[::-1]):
                for i, state in enumerate(initial):
                    graph26.restore(p,i,state)
                data, info, elapsed = sample(k)
                sig = signature([fingerprint(p,i,data) for i in range(16)]+[info["request"],info["flags"]])
                if gains is None:
                    gains = info["gains"]
                    values.extend(gains)
                check(gains == info["gains"], "changed first action or gain")
                check(compare.setdefault(k, sig) == sig, "paired rollout changed")
                prices[k].append(elapsed)
                details.append(dict(k=k, rollout_s=elapsed, sha256=sig, selector_ms=info["selector_ms"],
                                    replays=info["general"], tier=info["tier"], warnings=info["warnings"]))
                del data
            rows.append(dict(window=tick, measurements=details, gains=gains))
            for i, state in enumerate(initial):
                graph26.restore(p,i,state)
        data, info, elapsed = sample(128)
        if tick in SAMPLES:
            check(signature([fingerprint(p,i,data) for i in range(16)]+[info["request"],info["flags"]])
                  == compare[128], "parent progression")
        del data
        print(age, tick+1, round(elapsed,3), flush=True)
    costs = [statistics.median(prices[k]) for k in budget.OPTIONS]
    decision = budget.fit_price(values, costs)
    return dict(eligible=True, rows=rows, costs=costs, decision=decision, route=route,
                states=len(values), parents=list(history.TRAIN), options=list(budget.OPTIONS))


def combine(root):
    info = read(root/"receipts/models.json")
    data = decode(info)
    calibration = {}
    for age in budget.AGES:
        r = read(root/f"receipts/price-{age}.json")
        check(r["parents"] == list(history.TRAIN) and r["states"] == 96 and r["eligible"], "price cohort")
        data[age].update(costs=r["costs"], price=r["decision"]["price"])
        calibration[age] = dict(decision=r["decision"], seconds_gpu=r["seconds"])
    return dict(eligible=True, data=data, calibration=calibration,
                calibration_span_s=info["calibration_span_s"], calibration_process_s=info["calibration_process_s"],
                signal=info["held_signal"])


def schedule(seeds, layout, count):
    check(len(seeds) == 24 and len(set(seeds)) == 24 and count > 0 and count % 2 == 0, "work")
    if layout == "direct":
        return [(list(seeds), count)]
    return relay.intervals(seeds, layout, count)


def train(root, folder, job, *, layout, route, table):
    """Each learner starts at zero. Save all prescribed private-clock points even across swapping."""
    import gc
    import torch as t
    t.set_num_threads(1)
    seeds = job["seeds"]
    updates = job["updates"]
    check(seeds == list(relay.IDS) and updates in (4, 12, 512), "cohort and length")
    tasks = schedule(seeds, layout, updates)
    keep = STEPS if updates == 512 else (updates,)
    out = folder/"workers"
    trace = {str(s): [] for s in seeds}
    saved = {s: {} for s in trace}
    complete, costs, windows = {}, [], []
    phases = dict(rollout_s=0., learn_s=0., audit_s=0.)
    pauses = folder/"departure.pt"
    transfer = {}
    warnings = 0
    init = 0.
    start = time.time()
    begin = time.perf_counter()
    for j, (order, count) in enumerate(tasks):
        if j == 0 or layout == "waves":
            mark = time.perf_counter()
            p = make(root, out, job, order, route=route, table=table)
            init += p.sync()-mark
        elif j == 1:
            mark = p.sync()
            slots = {p.slot[i]["seed"]: dict(p.slot[i]) for i in range(8)}
            t.save({p.slot[i]["seed"]: graph26.take(p,i) for i in range(8)}, pauses)
            transfer.update(sha256=sha(pauses), bytes=pauses.stat().st_size, write_s=p.sync()-mark)
            mark = p.sync()
            p.line = list(order[:8])
            for i in range(8):
                new_seed(root,p,i,job)
            transfer.update(fill_s=p.sync()-mark)
        else:
            mark = p.sync()
            check(sha(pauses) == transfer["sha256"], "pause identity")
            states = t.load(pauses, map_location="cpu", weights_only=True)
            check(set(states) == set(slots) == set(order[8:]), "departure identities")
            for i, s in enumerate(order[8:], 8):
                p.slot[i] = slots[s]
                graph26.restore(p,i,states[s])
            transfer.update(restore_s=p.sync()-mark)
            del slots, states
        check([r["seed"] for r in p.slot] == order and not p.line, "slot transition")
        for i in range(count):
            warnings += relay.step(p, trace, costs, phases)
            for pos, slot in enumerate(p.slot):
                s = str(slot["seed"])
                u = slot["update"]
                check(len(trace[s]) == u and u <= updates, "private tick")
                if u in keep:
                    check(str(u) not in saved[s], "duplicate snapshot")
                    meta = p.checkpoint(pos)
                    path = out/s/meta["name"]
                    check(sha(path) == meta["sha256"] and len(meta["identity"]) == 7, "snapshot")
                    saved[s][str(u)] = meta
                    if u == updates:
                        complete[s] = dict(returned_s=p.sync()-begin, checkpoint=meta)
            if i+1 == count or (i+1) % 16 == 0:
                print(job["arm"], layout, j, i+1, count, round(p.sync()-begin, 2), warnings, flush=True)
        windows.append(dict(seeds=order, steps=count, end_s=p.sync()-begin))
        if layout == "waves":
            del p
            gc.collect()
    t.cuda.synchronize()
    inside = time.perf_counter()-begin
    check(set(complete) == trace.keys() and all(len(x) == updates for x in trace.values()), "finished roster")
    check(all(list(map(int,q)) == list(keep) for q in saved.values()), "all scheduled snapshots")
    work = updates*24*512*32
    high = sum(z["high"] for z in costs)
    if job["arm"] == "stock":
        check(not costs, "unmodified reference")
    else:
        expected = high*100+(work-high)*20
        check(sum(z["replayed" if job["arm"] == "noA" else "attempts"] for z in costs) == expected, "steps")
        if job["arm"] in ("periodic", "fixed"):
            check(high == work//4, "fixed amount")
    write(folder/"trace.json", dict(trajectory=trace, costs=costs))
    roster = {}
    for s, records in saved.items():
        path = out/s/"start.json"
        q = read(path)
        check(int(s) == q["seed"] and q["worlds"] == 512, "initialization")
        roster[s] = [q["initial_sha256"], q["schedule_sha256"]]
    prior = read(root.parent/"long23/audit/b2-tile02.json")["models"]
    check(roster == {k:[v["initial"], v["schedule"]] for k,v in prior.items()}, "same initialization")
    # The old .pt header describes the 0.2 ms pool shell. Decode mixed physics only from these sidecars.
    write(folder/"physics.json", dict(arm=job["arm"], route=route, low_ms=1., high_ms=.2,
          feedback_ms=2, positions=128, probabilities_not_shared=True, layout=layout,
          assignments=sha(folder/"trace.json"), snapshot_points=list(keep)))
    return dict(eligible=True, started_worker=start, train_s=time.perf_counter()-begin, inside_s=inside, work=work,
                decisions=work, rollout_intervals=windows, route=route, layout=layout, initialized_s=init, phases=phases,
                warnings=warnings, initial=roster, trace=sha(folder/"trace.json"), physics=sha(folder/"physics.json"),
                outputs=complete, snapshots=saved, transfer=transfer, high=high if costs else work,
                requested_steps=(100*high+20*(work-high)) if costs else 100*work,
                replays=sum(x["general"] for x in costs), selector_ms=sum(x["selector_ms"] for x in costs),
                warm_s=inside-init, peak_torch_bytes=t.cuda.max_memory_allocated(),
                checkpoints={k:{u:q["sha256"] for u,q in v.items()} for k,v in saved.items()})


def compare(f1, a, f2, b):
    check(a["initial"] == b["initial"], "parent identity")
    out = relay.compare_runs(f1, a, f2, b)
    drift = [(s, u) for s, snaps in a["snapshots"].items() for u, r in snaps.items()
             if r["identity"] != b["snapshots"][s][u]["identity"] or
             r["actor"] != b["snapshots"][s][u]["actor"]]
    out.update(eligible=out["eligible"] and not drift, changed_snapshots=drift,
               train_pair_s=[a["train_s"], b["train_s"]])
    return out


def admit(root, job):
    """No control credit. Diagnostics count actual cost, drift and implementation readiness separately."""
    available = {}
    for k in job["after"]:
        if read(root/f"state/{k}.json")["state"] == "done":
            r = read(root/f"receipts/{k}.json")
            check(r["plan"] == sha(root/"plan.json") and r["id"] == k and r["eligible"], "pilot evidence")
            available[k] = r
    tested, paired = {}, {}
    for arm in PILOT:
        names = [f"short-{b}-{arm}" for b in (1,2)]
        if all(k in available for k in names):
            first, second = names
            rec = compare(root/"runs"/first, available[first], root/"runs"/second, available[second])
            rec["high"] = [available[k]["high"] for k in names]
            rec["replays"] = [available[k]["replays"] for k in names]
            tested[arm] = rec
    for arm in ("waves", "direct"):
        if arm in tested and "priced" in tested:
            paired[arm] = []
            for b in (1,2):
                l, r = f"short-{b}-priced", f"short-{b}-{arm}"
                paired[arm].append(compare(root/"runs"/l, available[l], root/"runs"/r, available[r]))
    valid = (all(k in tested and tested[k]["eligible"] for k in ("priced","stock","direct","waves","periodic"))
             and all(x["eligible"] for p in paired.values() for x in p))
    if valid:
        valid = all(x < .97*y for x,y in zip(tested["priced"]["inside_pair_s"],
                                               tested["stock"]["inside_pair_s"], strict=True))
    return dict(eligible=bool(valid), tested=tested, layouts=paired, scope="12 updates. Cost screen only.")


def measure(root, folder, job):
    k = job["kind"]
    if k == "kernel":
        return kernel(root, folder)
    if k == "source":
        return models(root)
    if k == "price":
        return calibrate(root, folder, job)
    if k == "table":
        return combine(root)
    if k == "admission":
        return admit(root, job)
    arm = job["arm"]
    route = None if arm == "stock" else read(root/"receipts/compile.json")["route"]
    table = None if arm in ("stock", "periodic") else decode(read(root/"receipts/table.json"))
    if k == "pilot":
        return train(root, folder, job, layout=WIDTH[arm], route=route, table=table)
    check(k == "verify", "task")
    records = {}
    for layout in ("waves", "dynamic"):
        child = folder/layout
        child.mkdir()
        records[layout] = train(root, child, job, layout=layout, route=route, table=table)
        write(child/"training.json", records[layout])
    return compare(folder/"waves", records["waves"], folder/"dynamic", records["dynamic"])
