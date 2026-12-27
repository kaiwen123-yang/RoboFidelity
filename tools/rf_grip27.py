"""Cross-fitted private precision on LEAP Hand. Both training fidelities can be worse than native 1 ms."""
from __future__ import annotations

import time

from tools import rf_handshare26 as baseline
from tools.rf_pool import read, sha, check
from robofidelity import grip27 as g

HAND = "e5158921af9ac99d19de7ecb422dd802c3545321c72513616293834af4cb84be"
CPU = "a374b0f0ad265d0c3820e0013dc0e8ad1eb2b0e8e2243594e074f4070287874f"
BLOCKS = {i:list(range(k, k+6)) for i,k in enumerate(baseline.FULL,1)}
AGES = (448,384,128)
ARMS = ("native","high","low","periodic","random","physical","event","risk","benefit")
UPDATES = 16
WORLD = 1024


def design():
    d = {"check":dict(kind="check"),
         "release":dict(kind="release", hold=["../readout27/lanes-complete.json#plan","==",CPU], needs=["check"])}
    for age in AGES:
        for b, seeds in BLOCKS.items():
            for s in seeds:
                d[f"label-{age}-{s}"] = dict(kind="label", seed=s, age=age, group=b, needs=["release"])
        for b in BLOCKS:
            inputs = [f"label-{age}-{s}" for s in BLOCKS[3-b]]
            fit = f"fit-{age}-{b}"
            d[fit] = dict(kind="fit", age=age, group=b, needs=inputs)
            for s in BLOCKS[b]:
                d[f"test-{age}-{s}"] = dict(kind="test", age=age, group=b, seed=s, needs=[fit, f"label-{age}-{s}"])
    for order in (0,1):
        for b, seeds in BLOCKS.items():
            for i,s in enumerate(seeds):
                keys = []
                for arm in ARMS if (i+order)%2 == 0 else ARMS[::-1]:
                    k = f"train-{s}-{order}-{arm}"
                    q = f"exam-{s}-{order}-{arm}"
                    d[k] = dict(kind="train", seed=s, group=b, order=order, age=448, updates=UPDATES, arm=arm,
                                needs=[f"fit-448-{b}"] if arm in g.COLUMNS else ["release"])
                    d[q] = dict(kind="judge", seed=s, order=order, arm=arm, needs=[k])
                    keys.append(q)
                d[f"compare-{s}-{order}"] = dict(kind="compare", seed=s, order=order, needs=keys)
    return {k:dict(v,cpu=True,python="py42") for k,v in d.items()}


def path(root, b, seed, age):
    return root.parent/f"handshare26/runs/train-{b}-shared/p0/{seed}/u{age}.pt"


def jobs(root):
    check(sha(root.parent/"readout27/plan.json") == CPU, "CPU handoff")
    src = root.parent/"handshare26"
    check(sha(src/"plan.json") == HAND == read(src/"lanes-complete.json")["plan"], "hands")
    out = design()
    for b, ids in BLOCKS.items():
        rec = read(src/f"receipts/train-{b}-shared.json")
        check(rec["plan"] == HAND and rec["eligible"] and rec["mode"] == "pool6" and
              rec["job"]["seeds"] == ids, "parent receipt")
        for job in out.values():
            if job["kind"] not in ("label","train") or job["group"] != b:
                continue
            s, age = job["seed"], job["age"]
            item = rec["observations"][str(s)]["saved"][str(age)]
            check(sha(path(root,b,s,age)) == item["sha256"], "source identity")
            job["parent"] = item["sha256"]
            job["actor"] = item["actor"]
    return out


def start(root, job):
    from robofidelity import dex26 as h
    from robofidelity.hand_gpu26 import ActiveScene
    t = h.t
    t.set_num_threads(1)
    b,s,age = job["group"],job["seed"],job["age"]
    f = path(root,b,s,age)
    check(s in BLOCKS[b] and sha(f)==job["parent"],"parent changed")
    obj = t.load(f, weights_only=True, map_location="cpu")
    check((obj["seed"],obj["arm"],obj["task"],obj["ms"],obj["updates"]) ==
           (s,"motion","spin",5,age) and h.digest(obj["actor"]) == job["actor"], "checkpoint")
    actor = h.Agent(t.device("cpu"),s)
    actor.actor.load_state_dict(obj["actor"])
    actor.critic.load_state_dict(obj["critic"])
    actor.opt.load_state_dict(obj["optimizer"])
    actor.updates = age
    check(all(int(x["step"]) == 16*age for x in actor.opt.state.values()), "initial clock")
    # Sampling uses a new CPU stream. The old CUDA state is not a CPU generator state.
    sim = g.Plant(h.Native(WORLD,1,audit=True))
    env = ActiveScene(sim.p,"spin",s,True)
    return h,actor,sim,env


def features(h, agent, env, s, age, u):
    t = h.t
    generator = g.rng(t,s,age,u,0)
    agent.gen.set_state(generator.get_state())
    eps = t.stack([t.randn((env.n,16), generator=generator) for _ in range(h.ROLLOUT)])
    return g.features(agent,env,eps[0]),eps


def plan(name, n, take=None):
    import numpy as np
    if name in ("native","high","low"):
        return np.full((32,n), {"native":1,"high":2,"low":5}[name], dtype=np.int32)
    if name == "periodic":
        a = np.full((32,n),5,dtype=np.int32)
        a[::4] = 2
        return a
    check(name in ARMS and take.shape == (n,) and int(take.sum()) == n//4, "private coverage")
    return np.tile(np.where(take.cpu().numpy(),2,5),(32,1)).astype(np.int32)


def trial():
    """Check changing the timestep does not change world identity or any homogeneous calculation."""
    from robofidelity import dex26 as h
    from robofidelity.hand_gpu26 import ActiveScene
    t = h.t
    t.set_num_threads(1)
    n,s = 16, 2709889
    sim = g.Plant(h.Native(n,1,audit=True))
    env = ActiveScene(sim.p, "spin", s, True)
    agent = h.Agent(sim.p.device,s)
    actions = {}
    state = sim.take(env)
    for mode, code in (("native",1),("high",2),("low",5)):
        same = ActiveScene(h.Native(n,code,audit=True),"spin",s,True)
        sim.restore(env,state)
        x,z = features(h,agent,env,s,0,0)
        with sim.run(plan(mode,n)):
            val = agent.collect(env)
        features(h,agent,same,s,0,0)
        ordinary = agent.collect(same)
        check(all(t.equal(a,b) for a,b in zip(val,ordinary,strict=True)), "routing altered trajectory")
        actions[code] = val
    take = t.arange(n) % 4 == 0
    sim.restore(env,state)
    features(h,agent,env,s,0,0)
    with sim.run(plan("random",n,take)):
        sampled = agent.collect(env)
    for m,a,b in zip(sampled, actions[2], actions[5], strict=True):
        shape = [1,n]+[1]*(m.ndim-2)
        check(t.equal(m,t.where(take.view(*shape),a,b)), "mixed identity")
    y = g.targets(agent, actions, z)
    check(y.shape == (n,2), "proxy")
    return dict(eligible=True, worlds=n, clocks=[1,2,5], mixed=True, fields=len(sampled))


def label(root, folder, job):
    import numpy as np
    h, agent, sim, env = start(root,job)
    t = h.t
    age,s = job["age"],job["seed"]
    inputs,outputs,stats = [],[],[]
    for u in range(4):
        state = sim.take(env)
        data = {}
        for name,code in (("high",2),("low",5),("native",1)):
            sim.restore(env,state)
            features_,z = features(h,agent,env,s,age,u)
            if code == 2:
                inputs.append(features_)
            check(t.equal(features_,inputs[-1]), "first-action state")
            with sim.run(plan(name, WORLD)):
                data[code] = agent.collect(env)
            check(t.equal(data[code][1][0],data[2][1][0]), "first draw")
        # The 1 ms reference, computed last, becomes the next common parent.
        y = g.targets(agent,data,z)
        outputs.append(y)
        stats.append(dict(negative=int((y[:,1] < 0).sum()), positive=int((y[:,1] > 0).sum()),
                          low=y[:,0].sum().item(), high=(y[:,0]-y[:,1]).sum().item()))
        print(s, age, u+1, stats[-1],flush=True)
    f = folder/"labels.npz"
    np.savez_compressed(f,x=t.stack(inputs).numpy(), y=t.stack(outputs).numpy())
    return dict(eligible=True, labels=sha(f), windows=stats)


def rows(root,key):
    import torch as t
    import numpy as np
    t.set_num_threads(1)
    f = root/f"runs/{key}/labels.npz"
    r = read(root/f"receipts/{key}.json")
    check(sha(f) == r["labels"] and r["eligible"] and r["plan"]==sha(root/"plan.json"), "label digest")
    with np.load(f,allow_pickle=False) as z:
        return t.from_numpy(z["x"]), t.from_numpy(z["y"])


def fit(root, job):
    import torch as t
    t.set_num_threads(1)
    source = BLOCKS[3-job["group"]]
    check(job["needs"] == [f"label-{job['age']}-{s}" for s in source], "fit split")
    x,y = zip(*(rows(root,k) for k in job["needs"]),strict=True)
    check(len(x)==6, "parent count")
    return dict(eligible=True, model=g.fit(t.cat(x),t.cat(y)), source=source)


def fitted(root, j):
    k = j["needs"][0]
    rec = read(root/f"receipts/{k}.json")
    check(rec["source"] == BLOCKS[3-j["group"]] and j["seed"] not in rec["source"] and
          rec["job"]["age"] == j["age"] and rec["plan"] == sha(root/"plan.json"), "future information")
    return rec["model"]


def test(root,j):
    import torch as t
    t.set_num_threads(1)
    model = fitted(root,j)
    x,y = rows(root,j["needs"][1])
    trials = []
    for i, (a, value) in enumerate(zip(x,y,strict=True)):
        estimate = g.rank(a,model)
        ranks = dict(risk=estimate[:,0], benefit=estimate[:,1], physical=g.simple(a,"physical"),
                     event=g.simple(a,"event"), post=value[:,1],
                     random=t.rand(WORLD,generator=g.rng(t,j["seed"],j["age"],i,1)))
        trial = {}
        for name, rank in ranks.items():
            take = g.private_mask(rank, WORLD//4)
            trial[name] = dict(negative=int((value[take,1] < 0).sum()),
                               signed=float(value[take,1].sum()/value[:,0].sum().clamp_min(1e-18)))
        trials.append(trial)
    return dict(eligible=True, trials=trials)


def train(root, folder, j):
    h, agent, sim, env = start(root,j)
    t = h.t
    s, age, order, method = j["seed"], j["age"], j["order"], j["arm"]
    model = fitted(root,j) if method in g.COLUMNS else None
    trace = []
    for u in range(UPDATES):
        tic = time.perf_counter()
        x,noise = features(h,agent,env,s,age,u+10)
        take = None
        if method in g.COLUMNS:
            scores = g.rank(x,model)[:,g.COLUMNS.index(method)]
        elif method in ("physical","event"):
            scores = g.simple(x,method)
        elif method == "random":
            scores = t.rand(WORLD,generator=g.rng(t,s,age,u+10,1))
        if method not in ("native","high","low","periodic"):
            take = g.private_mask(scores,WORLD//4)
        request = plan(method,WORLD,take)
        start_roll = time.perf_counter()
        with sim.run(request) as counts:
            data = agent.collect(env)
        last = time.perf_counter()
        perm = g.rng(t,s,age,u+10,2+order)
        agent.gen.set_state(perm.get_state())
        info = agent.update(data)
        step, duration = info["update"], time.perf_counter()-last
        check(step == age+u+1 and all(int(a["step"]) == step*16 for a in agent.opt.state.values()),
              "learning clock")
        trace.append(dict(performance=info, rollout_s=last-start_roll, preparation_s=start_roll-tic, learn_s=duration,
                          substeps=sum(v*(50//k) for k,v in counts.items()), actions=counts,
                          actor=h.digest(agent.actor.state_dict()),
                          noise=h.digest(dict(draws=noise)), order=h.digest(dict(rng=agent.gen.get_state())),
                          request=h.digest(dict(request=t.from_numpy(request)))))
        if (u+1)%4 == 0:
            print(s,method,order,step,trace[-1]["substeps"],flush=True)
    f = folder/"actor.pt"
    t.save(agent.actor.state_dict(),f)
    return dict(eligible=True, weights=sha(f), progress=trace, actor=trace[-1]["actor"],
                scope="CPU native, fresh episode and random streams, original parent network and optimizer.")


def judge(root,j):
    from robofidelity import dex26 as h
    from tools.rf_dex26 import evaluate
    t = h.t
    t.set_num_threads(1)
    k, = j["needs"]
    rec = read(root/f"receipts/{k}.json")
    f = root/f"runs/{k}/actor.pt"
    check(rec["weights"] == sha(f) and all(j[x] == rec["job"][x] for x in ("seed","order","arm")), "identity")
    actor = h.Agent(t.device("cpu"),j["seed"]).actor
    actor.load_state_dict(t.load(f,map_location="cpu",weights_only=True))
    check(h.digest(actor.state_dict()) == rec["actor"], "actor")
    z = [evaluate("spin",actor.eval(),scenario,32,dt=1.)[0] for scenario in baseline.PANELS]
    for panel in z:
        baseline.validate_panel(panel)
    return dict(eligible=True, snapshot_pass=baseline.qualified(z), scores=z, weights=rec["weights"],
                scope="A single endpoint. No consecutive deliveries and no GPU speed claim.")


def compare(root,j):
    control, common = {}, set()
    for name in j["needs"]:
        rec = read(root/f"receipts/{name}.json")
        q = rec["job"]
        k, = q["needs"]
        tr = read(root/f"receipts/{k}.json")
        check(q["seed"] == j["seed"] and q["order"] == j["order"] and rec["weights"] == tr["weights"]
              and rec["snapshot_pass"] == baseline.qualified(rec["scores"]), "paired judge")
        common.add((tr["job"]["parent"], tuple((x["noise"],x["order"]) for x in tr["progress"])))
        control[q["arm"]] = dict(pass_at_end=rec["snapshot_pass"], total=sum(x["success"] for x in rec["scores"]),
                                 drop=sum(x["drop"] for x in rec["scores"]), limit=sum(x["limit"] for x in rec["scores"]),
                                 steps=sum(x["substeps"] for x in tr["progress"]))
    check(len(common) == 1 and set(ARMS)==set(control), "coverage")
    check(all(control[k]["steps"] == 16*32*256*(25+3*10) for k in ARMS[3:]), "same budget")
    return dict(eligible=True, methods=control)


def measure(root, folder, job):
    kind = job["kind"]
    if kind == "check":
        return trial()
    if kind == "release":
        check(read(root.parent/"readout27/lanes-complete.json")["plan"] == CPU, "CPU release")
        return dict(eligible=True, cpu=CPU, previous=HAND)
    if kind == "label":
        return label(root,folder,job)
    if kind == "fit":
        return fit(root,job)
    if kind == "test":
        return test(root,job)
    if kind == "train":
        return train(root,folder,job)
    if kind == "judge":
        return judge(root,job)
    check(kind == "compare", "unknown operation")
    return compare(root,job)
