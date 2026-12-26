"""Go2 private precision over a full 32-action rollout, tested on actual on-policy branches."""
from __future__ import annotations

from pathlib import Path
import hashlib
import time
from unittest.mock import patch

from tools import rf_value26 as v, rf_opportunity26 as opp
from tools.rf_pool import check, read, sha
from tools.rf_reconcile26 import GPU
from robofidelity import exchange26 as ex, value26

TENURE = "592dc452ca89e8b92e6620de32961341212ba6a2d872946fcf7827e066a60f28"
TRAIN = tuple(range(2319001, 2319017))
TEST = tuple(range(2319025, 2319049))
AGES = (448, 256, 64)
CODES = (4, 10)
ARMS = ("low", "periodic", "random", "physical", "event", "energy", "exchange", "post")
REPS = 4


def design():
    """At most three concurrent calibration jobs while tenure26 owns 18 CPU slots."""
    out = {}
    lanes = [None]*3
    release = ["../tenure26/lanes-complete.json#plan", "==", TENURE]
    for age in AGES:
        labels = []
        for s in TRAIN:
            for rep in range(REPS):
                name = f"label-{age}-{s}-{rep}"
                job = dict(kind="label", age=age, seed=s, rep=rep, dt=.4)
                if age in (448, 256):
                    j = len(labels) % 3
                    if lanes[j] is not None:
                        job["after"] = [lanes[j]]
                    lanes[j] = name
                else:
                    job["hold"] = release
                labels.append(name)
                out[name] = job
        models = []
        for code in CODES:
            name = f"fit-{age}-{code}"
            out[name] = dict(kind="fit", age=age, code=code, needs=labels, hold=release)
            models.append(name)
        for s in TEST:
            name = f"fork-{age}-{s}"
            out[name] = dict(kind="paired", age=age, seed=s, dt=.4, needs=models, hold=release)
            if age == 448:
                for order in range(v.ROUNDS):
                    out[f"screen-{s}-{order}"] = dict(kind="screen", seed=s, order=order,
                                                       needs=[name], hold=release)
    return {k: dict(j, cpu=True, python="py40") for k, j in out.items()}


def parent(root, seed):
    check(2319000 < seed <= 2319048, "not a development seed")
    return root.parent/"long23"/f"train/b{1 if seed <= 2319024 else 2}-tile02/p0"/str(seed)


def jobs(root):
    base = root.parent
    check(sha(base/"tenure26/plan.json") == TENURE, "CPU handoff")
    check(not set(TRAIN) & set(TEST), "fitting overlap")
    refs = {b: read(base/f"long23/receipts/b{b}-tile02.json") for b in (1, 2)}
    out = design()
    for j in out.values():
        if j["kind"] in ("paired", "label"):
            s, age = j["seed"], j["age"]
            ref = refs[1 if s in TRAIN else 2]
            ck = parent(root, s)/f"update-{age:06d}.pt"
            j["parent"] = sha(ck)
            check(ref["verified"] and ref["plan"] == GPU and
                  ref["models"][str(s)]["ck"][str(age)] == j["parent"], "parent mismatch")
    return out


def fingerprint(x):
    return hashlib.sha256(x.detach().contiguous().numpy().tobytes()).hexdigest()


def draws(t, seed, age, suffix):
    """No generator is shared with calibration, evaluation, or a neighbor. Step zero stays fixed."""
    check(suffix in range(REPS+1), "noise stream")
    base = 86000000000 + seed*100000 + age*100
    def gen(i):
        return t.Generator().manual_seed(base+i)
    first = t.randn(1, 512, 12, generator=gen(0))
    rest = t.randn(31, 512, 12, generator=gen(1+suffix))
    return t.cat((first, rest)), t.rand((32, 512), generator=gen(21)), gen(31)


def inputs(root, job):
    with patch.object(v, "parent", parent):
        lane, net, env, _, _, _, high, _ = v.inputs(root, job, root.parent/"next22/lib")
    t = lane.t
    s, age = job["seed"], job["age"]
    noise, rnd, g = draws(t, s, age, job.get("rep", REPS))
    with t.no_grad():
        cmd = lane.command(env.plan, env.clock)
        act = (net.actor(env.observe(cmd)) + noise[0]*net.logstd.exp()).tanh()
        ctrl = lane.Q0[7:] + lane.SCALE*act
        ctrl[:, ::3] += env.plan[:, 6, None]
        x = ex.features(env.q, env.v, ctrl.clamp(lane.LO, lane.HI), env.hist.hist, env.hist.last,
                        env.shape.held, cmd, env.clock, env.phase, env.gyro, env.plan[:, 6], env.plan[:, 5],
                        env.last, act, lane.JL, lane.JH, noise[0], age)
    check(bool(t.isfinite(x).all()) and not env.p.warnings(), "invalid parent")
    return lane, net, env, high, noise, rnd, g, x


def label(root, folder, job):
    import numpy as np
    lane, net, env, hi, noise, rnd, _, x = inputs(root, job)
    start = env.snapshot()
    def fixed(mode, lo):
        return v.fork(env, net, lane, start, noise, rnd, hi, lo, job, mode)
    h, ref, _ = fixed("high", lane.physics(.4, engine=True))
    table = {}
    y = {}
    for code in CODES:
        low, info, _ = fixed("low", lane.physics(code/10, engine=True))
        y[str(code)] = ex.supervision(net, h, low, noise).numpy()
        table[code] = info
    file = folder/"labels.npz"
    np.savez_compressed(file, x=x.numpy(), **y)
    return dict(eligible=True, labels=sha(file), state=fingerprint(start["phys"]), x=fingerprint(x),
                first=fingerprint(noise[0]), suffix=fingerprint(noise[1:]), ref=ref, low=table)


def correlation(a, b):
    a, b = a.double()-a.double().mean(), b.double()-b.double().mean()
    den = float(a.norm()*b.norm())
    return float(a@b)/den if den > 0 else None


def fit(root, job):
    import numpy as np
    import torch as t
    t.set_num_threads(1)
    bank, outcomes, diag = [], [], {}
    check(len(job["needs"]) == len(TRAIN)*REPS, "replica coverage")
    for idx, s in enumerate(TRAIN):
        rows, xs, ys = [], [], []
        for i, k in enumerate(job["needs"][idx*REPS:(idx+1)*REPS]):
            r = read(root/f"receipts/{k}.json")
            f = root/f"runs/{k}/labels.npz"
            q = r["job"]
            check(q["seed"] == s and q["age"] == job["age"] and q["rep"] == i and
                  sha(f) == r["labels"], "labels")
            with np.load(f, allow_pickle=False) as a:
                x = t.from_numpy(a["x"])
                check(r["x"] == fingerprint(x), "wrong features")
                xs.append(x)
                ys.append(t.from_numpy(a[str(job["code"])]))
            rows.append(r)
        check(all(len({r[k] for r in rows}) == 1 for k in ("first", "state", "x")) and
              len({r["suffix"] for r in rows}) == REPS, "matched first action, independent continuations")
        y = t.stack(ys)
        bank.append(xs[0])
        outcomes.append(y)
        diag[s] = {}
        for j, name in enumerate(ex.OUTPUTS):
            z = y[:, :, j]
            a, b = z[:2].mean(0), z[2:].mean(0)
            diag[s][name] = dict(split_corr=correlation(a, b),
                                 common=int((ex.score_mask(t.stack((a, b)))).all(0).sum()),
                                 single_corr=[correlation(z[i], z[l]) for i in range(REPS) for l in range(i)])
    model = ex.fit(t.stack(bank), t.stack(outcomes))
    return dict(eligible=True, parents=list(TRAIN), model=model, repeatability=diag)


def cycle(env, lane, start, net, noise, high, low, seed):
    """Equal total budget comparator, complete trajectory with the original feedback clock."""
    env.restore(start)
    p = env.p
    p.count[:] = 0
    act, roster = p.act, []
    def route(_, ctrl, down):
        flag = len(roster) % 4 == seed % 4
        roster.append(flag)
        return act(high if flag else low, ctrl, down)
    tic = time.perf_counter()
    with patch.object(p, "act", route):
        b = lane.batch(env.rollout(net, noise, high))
    dt = time.perf_counter()-tic
    check(len(roster) == 32 and sum(roster) == 8 and not p.warnings(), "cycle")
    return b, dict(substeps=int(p.count[1]), newton=int(p.count[0]), rollout_s=dt, phase=seed % 4)


def paired(root, folder, job):
    lane, net, env, high, noise, rnd, gen, x = inputs(root, job)
    t = lane.t
    seed = job["seed"]
    check(seed in TEST and seed not in TRAIN, "split")
    orders = [lane.orders(gen, 16384) for _ in range(v.ROUNDS)]
    start, ck, w = env.snapshot(), net.keep(), net.vector()
    vectors = [{} for _ in orders]
    # All deployable rosters are frozen before any high- or low-fidelity branch is sampled.
    predictions, fits, sec = {}, {}, {}
    for k, code in zip(job["needs"], CODES, strict=True):
        f = root/f"receipts/{k}.json"
        r = read(f)
        check(r["parents"] == list(TRAIN) and r["job"]["age"] == job["age"] and
              r["job"]["code"] == code, "calibration")
        fits[code] = sha(f)
        model = ex.tensor_model(r["model"], "cpu")
        tic = time.perf_counter()
        est = ex.predict(x, model)
        masks = ex.score_mask(est.T)
        sec[code] = time.perf_counter()-tic
        predicted = dict(random=rnd[0], physical=value26.rank(x, "physical"), event=value26.rank(x, "event"),
                         energy=est[:, 0], exchange=est[:, 1])
        check(t.isfinite(est).all() and masks.shape == (2, 512), "fitted scores")
        predictions[code] = predicted
    def solve(mode, lo, ranks=rnd):
        return v.fork(env, net, lane, start, noise, ranks, high, lo, job, mode)
    h, ref, _ = solve("high", lane.physics(.4, engine=True))
    probe = h["x"][::4].clone()
    def optimize(tag, b):
        rows = []
        for i, o in enumerate(orders):
            z = v.effects(net, ck, lane, b, o, probe)
            if job["age"] == 448:
                vectors[i][tag] = z[0].clone()
            rows.append(z)
        return rows
    exact = optimize("high", h)
    table, predictive = {}, {}
    for code in CODES:
        low = lane.physics(code/10, engine=True)
        cheap, lowinfo, _ = solve("low", low)
        y = ex.supervision(net, h, cheap, noise)
        ranks = dict(predictions[code], post=y[:, 0])
        pred = {}
        for i, name in enumerate(ex.OUTPUTS):
            est = ranks[name]
            take = ex.score_mask(est[None])[0]
            pred[name] = dict(corr=correlation(est, y[:, i]),
                              contrast=float((y[take, i].mean()-y[~take, i].mean())/
                                             y[:, 0].mean().clamp_min(1.e-14)),
                              energy_share=float(y[take, 0].sum()/y[:, 0].sum().clamp_min(1.e-14)))
        predictive[code] = pred
        for arm in ARMS:
            tag = f"{code}-{arm}"
            if arm == "low":
                b, info = cheap, lowinfo
            elif arm == "periodic":
                b, info = cycle(env, lane, start, net, noise, high, low, seed)
            else:
                score = ranks[arm]
                take = ex.score_mask(score[None])[0]
                b, info, _ = solve("random", low, score[None].expand(32, -1))
                check(info["mask"] == fingerprint(take[None].expand(32, -1)), "selection identity")
                check(opp.consistency(t, h, cheap, b, take, lane.NAMES) is None, "rollout identity")
            if arm != "low":
                check(info["substeps"] == 320*(1280+384*low[1]), "equal work")
            z = optimize(tag, b)
            table[tag] = dict(physical=info, metrics=[v.delta(a, b0, w) for a, b0 in zip(exact, z, strict=True)],
                              value_sse=float((b["value"]-h["value"]).double().square().mean()),
                              swaps=int((b["swap"] != h["swap"]).sum()), terminal=int((b["term"] != h["term"]).sum()))
            print(tag, table[tag]["swaps"], info["substeps"], flush=True)
    files = {}
    if job["age"] == 448:
        for j, actors in enumerate(vectors):
            f = folder/f"order-{j}.pt"
            t.save(actors, f)
            files[j] = sha(f)
    return dict(eligible=True, reference=ref, table=table, predictive=predictive, predict_s=sec, fits=fits,
                actors=files, state=fingerprint(start["phys"]), first=fingerprint(noise[0]),
                suffix=fingerprint(noise[1:]), x=fingerprint(x),
                scope="CPU diagnostics. Post uses future data. 32 actions under each private roster. Not E12.")


def measure(root, folder, job):
    if job["kind"] == "label":
        return label(root, folder, job)
    if job["kind"] == "fit":
        return fit(root, job)
    if job["kind"] == "paired":
        return paired(root, folder, job)
    check(job["kind"] == "screen", "unknown task")
    return opp.screen(root, job)
