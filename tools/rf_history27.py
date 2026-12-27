"""Learn allocation on real histories, then compare cumulative native PPO and paired behavior."""
from __future__ import annotations

import time
from unittest.mock import patch

from robofidelity import exchange26 as ex, history27 as h, value26
from tools import rf_cpu_lane as lane, rf_exchange26 as old, rf_relay26 as relay, rf_value26 as v
from tools.rf_pool import check, read, sha
from tools.rf_reconcile26 import GPU

AGES = (448, 256, 64)
TRAIN = tuple(range(2319001, 2319017))
VALID = tuple(range(2319017, 2319025))
TEST = tuple(range(2319025, 2319049))
ARMS = ("high", "low", "periodic", "random", "event", "physical",
        "oldenergy", "oldexchange", "energy", "metric")
ORDERS = (0, 1)
WINDOWS = 12
UPDATES = 20
PARENT = 448


def design():
    out = {}
    for age in AGES:
        labels = []
        for s in TRAIN:
            k = f"sample-{age}-{s}"
            out[k] = dict(kind="sample", age=age, seed=s, windows=WINDOWS)
            labels.append(k)
        fit = f"fit-{age}"
        out[fit] = dict(kind="fit", age=age, needs=labels)
        for s in VALID:
            out[f"hold-{age}-{s}"] = dict(kind="hold", age=age, seed=s, windows=WINDOWS, needs=[fit])
    for order in ORDERS:
        for i, s in enumerate(TEST):
            cohort = []
            for arm in (ARMS if (i+order) % 2 == 0 else ARMS[::-1]):
                k = f"train-{s}-{order}-{arm}"
                dep = [f"fit-{PARENT}"] if arm in h.COLUMNS else []
                out[k] = dict(kind="train", age=PARENT, seed=s, order=order, arm=arm, updates=UPDATES, needs=dep)
                out["panel-"+k[6:]] = dict(kind="panel", seed=s, order=order, arm=arm, needs=[k])
                cohort.append("panel-"+k[6:])
            out[f"pair-{s}-{order}"] = dict(kind="pair", seed=s, order=order, needs=cohort)
    return {k: dict(j, cpu=True, python="py40") for k, j in out.items()}


def checkpoint(root, seed, age):
    return old.parent(root, seed)/f"update-{age:06d}.pt"


def jobs(root):
    check(set(TRAIN) | set(VALID) | set(TEST) == set(range(2319001, 2319049)), "coverage")
    check(TRAIN == old.TRAIN and TEST == old.TEST and len(TRAIN)+len(VALID)+len(TEST) == 48, "split")
    refs = {b: read(root.parent/f"long23/receipts/b{b}-tile02.json") for b in (1, 2)}
    _, previous = relay.frozen_fit(root, 10)
    out = design()
    cache = {}
    for j in out.values():
        if j["kind"] in ("train", "sample", "hold"):
            s, age = j["seed"], j["age"]
            ref = refs[1 if s <= TRAIN[0]+23 else 2]
            if (s, age) not in cache:
                ck = checkpoint(root, s, age)
                cache[s, age] = sha(ck)
                check(ref["verified"] and ref["plan"] == GPU and cache[s, age] ==
                      ref["models"][str(s)]["ck"][str(age)], "parent mismatch")
            j["parent"] = cache[s, age]
        if j.get("arm") in ("oldenergy", "oldexchange") and j["kind"] == "train":
            j["previous"] = previous
    return out


def inputs(root, j):
    lane.bind(root.parent/"next22/lib")
    t = lane.t
    s, age = j["seed"], j["age"]
    f = checkpoint(root, s, age)
    check(sha(f) == j["parent"], "changed parent")
    ck = t.load(f, map_location="cpu", weights_only=True)
    check(ck["seed"] == s and ck["update"] == age and ck["protocol"]["training_worlds"] == 512
          and ck["protocol"]["dt_ms"] == .2 and len(ck["optimizer"]["state"]) == 17 and
          all(int(x["step"]) == age*32 for x in ck["optimizer"]["state"].values()), "clock")
    net = lane.Learner(ck=ck)
    task = lane.Task(512, s)
    check(old.fingerprint(task.plan) == ck["schedule_sha256"], "original commands")
    return t, net, task, lane.physics(.2, engine=True), lane.physics(1., engine=True)


def generator(t, seed, age, stream):
    check(stream in (0, 1, 2, 3), "stream")
    return t.Generator().manual_seed(731000000000 + seed*10000 + age*10 + stream)


def trained(root, age):
    f = root/f"receipts/fit-{age}.json"
    entry = read(f)
    check(entry["plan"] == sha(root/"plan.json") and entry["parents"] == list(TRAIN)
          and entry["job"]["age"] == age and entry["eligible"], "model split")
    return h.tensor_model(entry["model"], "cpu"), sha(f)


def sample(root, folder, j):
    import numpy as np
    t, net, env, high, low = inputs(root, j)
    s, age = j["seed"], j["age"]
    hold = j["kind"] == "hold"
    check(s in (VALID if hold else TRAIN) and j["windows"] == WINDOWS, "cohort")
    model, source = trained(root, age) if hold else (None, None)
    noise, coins = (generator(t, s, age, i) for i in (0, 1))
    xs, ys, rows = [], [], []
    for u in range(WINDOWS):
        z = t.randn(32, 512, 12, generator=noise)
        uniform = t.rand(512, generator=coins)
        state = env.snapshot()
        x = h.first_action(net, env, lane, z[0], age)
        predictions = dict(random=uniform, event=value26.rank(x, "event"), physical=value26.rank(x, "physical"))
        if hold:
            predictions.update(zip(h.COLUMNS, ex.predict(x, model).T, strict=True))
        masks = {k: ex.score_mask(rank[None])[0] for k, rank in predictions.items()}
        # After computing all masks, sample the low counterfactual. Only the high branch advances time.
        light, cost, _ = v.fork(env, net, lane, state, z, None, high, low, j, "low")
        ref, base, _ = v.fork(env, net, lane, state, z, None, high, low, j, "high")
        targets = h.labels(net, ref, light, z)
        coverage = {}
        for name, target in zip(h.COLUMNS, targets.T, strict=True):
            denom = float(target.sum())
            coverage[name] = {k: float(target[take].sum())/denom if denom > 0 else None
                              for k, take in masks.items()}
            coverage[name]["post"] = float(target.topk(128).values.sum())/denom if denom > 0 else None
        xs.append(x)
        ys.append(targets)
        row = dict(window=u+1, stopped=int((x[:, 0] == 0).sum()), held_max=int(state["held"].max()),
                   clock_max=int(state["clock"].max()), initial=old.fingerprint(state["phys"]),
                   reference=base, low=cost, coverage=coverage)
        rows.append(row)
        print(u+1, row["stopped"], row["held_max"], row["clock_max"], flush=True)
    f = folder/"labels.npz"
    np.savez_compressed(f, x=t.stack(xs).numpy(), y=t.stack(ys).numpy())
    return dict(eligible=True, labels=sha(f), windows=rows, fit=source,
                scope="Parent frozen, continuous high history, low fork discarded each window. No training credit.")


def fit(root, j):
    import numpy as np
    import torch as t
    t.set_num_threads(1)
    xs, ys = [], []
    for seed, k in zip(TRAIN, j["needs"], strict=True):
        p = root/"runs"/k/"labels.npz"
        rec = read(root/f"receipts/{k}.json")
        check(rec["job"]["seed"] == seed and rec["job"]["age"] == j["age"] and
              rec["job"]["kind"] == "sample" and sha(p) == rec["labels"], "calibration identity")
        with np.load(p, allow_pickle=False) as data:
            check(data["x"].shape == (WINDOWS, 512, len(ex.FEATURES)) and
                  data["y"].shape == (WINDOWS, 512, 2), "calibration shapes")
            xs.append(t.from_numpy(data["x"]))
            ys.append(t.from_numpy(data["y"]))
    model = h.fit(t.cat(xs), t.cat(ys))
    return dict(eligible=True, model=model, parents=list(TRAIN))


def rank(root, j):
    arm = j["arm"]
    if arm.startswith("old"):
        old_model, digest = relay.frozen_fit(root, 10)
        check(j["previous"] == digest, "old fit")
        model = ex.tensor_model(old_model, "cpu")
        col = ex.OUTPUTS.index(arm[3:])
    elif arm in h.COLUMNS:
        model, digest = trained(root, j["age"])
        col = h.COLUMNS.index(arm)
    else:
        return None, None
    return lambda x: ex.predict(x, model)[:, col], digest


def advance(t, net, env, noise, uniform, hi, lo, arm, selector, age):
    check(arm in ARMS and noise.shape == (32, 512, 12), "clock")
    masks = []
    started = time.perf_counter()
    if arm not in ("low", "high", "periodic"):
        if arm == "random":
            scores = uniform
        else:
            x = h.first_action(net, env, lane, noise[0], age)
            scores = selector(x) if selector else value26.rank(x, arm)
        check(bool(t.isfinite(scores).all()), "invalid score")
        take = ex.score_mask(scores[None])[0]
    select_s = time.perf_counter()-started
    p = env.p
    p.count[:] = 0
    act = p.act
    def request(_, ctrl, down):
        if arm in ("high", "low", "periodic"):
            high = arm == "high" or (arm == "periodic" and len(masks) % 4 == 0)
            masks.append(t.full((512,), high))
            return act(hi if high else lo, ctrl, down)
        masks.append(take)
        act(hi, ctrl, down, take.numpy())
        return act(lo, ctrl, down, (~take).numpy())
    with patch.object(p, "act", request):
        data = lane.batch(env.rollout(net, noise, hi))
    roster = t.stack(masks)
    expected = {"high": 16384, "low": 0}.get(arm, 4096)
    count = int(roster.sum())
    check(roster.shape == (32, 512) and count == expected and not p.warnings(), "request budget")
    check(arm == "periodic" or bool((roster == roster[0]).all()), "persistence")
    check(int(p.count[1]) == 10*(count*hi[1]+(16384-count)*lo[1]), "physics accounting")
    return data, dict(rollout_s=time.perf_counter()-started, selection_s=select_s,
                      mask=old.fingerprint(roster), high=count, substeps=int(p.count[1]), newton=int(p.count[0]))


def train(root, folder, j):
    t, net, env, hi, lo = inputs(root, j)
    s, age, order, arm = j["seed"], j["age"], j["order"], j["arm"]
    check(s in TEST and age == PARENT and j["updates"] == UPDATES and order in ORDERS, "training scope")
    selector, model = rank(root, j)
    noise, coins, perms = (generator(t, s, age, i) for i in (0, 1, 2+order))
    first = dict(actor=old.fingerprint(net.vector()), state=old.fingerprint(env.snapshot()["phys"]),
                 schedule=old.fingerprint(env.plan))
    rows = []
    for i in range(UPDATES):
        z = t.randn(32, 512, 12, generator=noise)
        ranks = t.rand(512, generator=coins)
        # Selection is complete before any branch earns a reward. No future PPO order is consulted.
        data, costs = advance(t, net, env, z, ranks, hi, lo, arm, selector, age)
        indices = lane.orders(perms, 16384)
        tic = time.perf_counter()
        lane.update(net, data, indices, 512)
        elapsed = time.perf_counter()-tic
        check(all(int(net.opt.state[p]["step"]) == (age+i+1)*32 and bool(t.isfinite(p).all())
                  for p in net.params), "PPO update")
        rows.append(dict(**costs, step=i+1, noise=old.fingerprint(z), permutation=old.fingerprint(t.stack(indices)),
                         actor=old.fingerprint(net.vector()), fall=int(data["fall"].sum()),
                         term=int(data["term"].sum()), swaps=int(data["swap"].sum()), learn_s=elapsed,
                         locked=int(data["lock"].sum()), speed_mae=float(data["err"].mean()),
                         reward=float(data["r"].mean())))
        if i % 4 == 3:
            print(s, order, arm, i+1, rows[-1]["reward"], flush=True)
    ck = folder/"actor.pt"
    t.save(net.vector(), ck)
    return dict(eligible=True, initial=first, model=model, rows=rows, weights=sha(ck),
                scope="New native episode and new private draws, 20 continuous PPO updates. CPU diagnostic.")


def panel(root, j):
    from robofidelity import strict
    lane.bind(root.parent/"next22/lib")
    t = lane.t
    k, = j["needs"]
    rec = read(root/f"receipts/{k}.json")
    file = root/f"runs/{k}/actor.pt"
    check(sha(file) == rec["weights"] and all(rec["job"][key] == j[key] for key in ("seed", "arm", "order")),
          "panel binding")
    agent = lane.net(12)
    vec = t.load(file, map_location="cpu", weights_only=True)
    t.nn.utils.vector_to_parameters(vec, agent.parameters())
    check(old.fingerprint(t.nn.utils.parameters_to_vector(agent.parameters())) == rec["rows"][-1]["actor"],
          "actor load")
    ids, commands = strict.commands(False, sets=2)
    score, plant = lane.drive(agent, ids, commands, lane.physics(.2, engine=True))
    check(score["out_of"] == 60 and score["worlds"] == 72 and not plant.warnings(), "native screen")
    return dict(eligible=True, score=score, actor=old.fingerprint(vec), weights=sha(file),
                scope="60 stop commands in 72 worlds, CPU development screen only.")


def pair(root, j):
    rows = {}
    common = set()
    for key in j["needs"]:
        q = read(root/f"receipts/{key}.json")
        k, = q["job"]["needs"]
        tr = read(root/f"receipts/{k}.json")
        arm = q["job"]["arm"]
        check(q["job"]["seed"] == j["seed"] and q["job"]["order"] == j["order"]
              and q["weights"] == tr["weights"] and len(tr["rows"]) == UPDATES, "matched paths")
        common.add((tr["job"]["parent"], *tr["initial"].values(),
                    tuple((x["noise"], x["permutation"]) for x in tr["rows"])))
        rows[arm] = dict(strict=q["score"]["strict"], falls=q["score"]["fall"], limits=q["score"]["joint_limit"],
                         world_actions=sum(x["high"] for x in tr["rows"]),
                         substeps=sum(x["substeps"] for x in tr["rows"]), actor=q["actor"])
    check(len(common) == 1 and set(rows) == set(ARMS), "matched exogenous inputs")
    check(len({rows[k]["substeps"] for k in ARMS[2:]}) == 1, "matched physics count")
    return dict(eligible=True, results=rows)


def measure(root, folder, job):
    k = job["kind"]
    if k in ("sample", "hold"):
        return sample(root, folder, job)
    if k == "fit":
        return fit(root, job)
    if k == "train":
        return train(root, folder, job)
    if k == "panel":
        return panel(root, job)
    check(k == "pair", "job kind")
    return pair(root, job)
