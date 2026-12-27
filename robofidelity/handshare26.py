"""Independent LEAP Hand policies sharing a batched plant and keeping their native PPO update."""
from __future__ import annotations

import time

import torch as t

from robofidelity import dex26 as h
from robofidelity.hand_gpu26 import ActiveScene, Device
from tools.rf_pool import check, sha, write

WORLD = 1024
TASK_STATE = ("episode", "age", "hold", "goal_id", "last", "targets", "push", "start_push")
PLANT_STATE = ("q", "v", "u", "wrench", "over", "warm", "time", "counts", "mpos", "mquat")
POINTS = (128, 256, 384, 448, 512)


class SharedScene(ActiveScene):
    """The scenario generator needs a local world index. Target lookup needs a storage index."""
    def __init__(self, plant, keys, world=WORLD):
        self.world = world
        check(plant.n == len(set(keys))*world == len(keys)*world, "policy count")
        seed = t.tensor(keys, dtype=t.long, device=plant.device).repeat_interleave(world)
        super().__init__(plant, "spin", seed, True)

    def reset(self, mask):
        global_index = self.index
        self.index = global_index % self.world
        try:
            super().reset(mask)
        finally:
            self.index = global_index


@t.no_grad()
def collect(scene, agents, world=WORLD):
    """Preserve network shapes, generator draws and stacking layout of a single original Agent."""
    rows = []
    check(scene.n == len(agents)*world, "sample dimensions")
    def evaluate(key, x):
        return t.cat([getattr(a, key)(obs) for a, obs in zip(agents, x.split(world), strict=True)])
    for _ in range(h.ROLLOUT):
        obs = scene.observe()
        live = scene.age >= h.SETTLE
        eps = t.cat([t.randn((world, 16), generator=a.gen, device=a.device) for a in agents])
        raw = evaluate("actor", obs) + h.STD*eps
        value = evaluate("critic", obs).squeeze(1)
        fields, _, _ = scene.advance(raw.tanh())
        boot = evaluate("critic", scene.observe()).squeeze(1)
        reward, lost, timeout = fields[:3]
        done = lost | timeout
        rows.append((obs, raw, -.5*eps.square().sum(1), value, reward, lost, done, boot, live, *fields[3:]))
        if done.any():
            scene.reset(done)
    arrays = tuple(t.stack(fields) for fields in zip(*rows, strict=True))
    return [tuple(x[:, i*world:(i+1)*world].contiguous() for x in arrays) for i in range(len(agents))]


def traces(agent, scene, index, batch, world=WORLD):
    sl = slice(index*world, (index+1)*world)
    states = {k: v for k, v in agent.actor.state_dict().items()}
    states.update({"critic."+k: v for k, v in agent.critic.state_dict().items()})
    optim = {f"{i}.{k}": v for i, p in enumerate(agent.params) for k, v in agent.opt.state[p].items()}
    check(len(optim) == 3*len(agent.params), "optimizer coverage")
    return dict(model=h.digest(states), adam=h.digest(optim), rng=h.digest({"g": agent.gen.get_state()}),
                task=h.digest({k: getattr(scene, k)[sl] for k in TASK_STATE}),
                plant=h.digest({k: getattr(scene.p, k)[sl] for k in PLANT_STATE}),
                trajectory=h.digest({str(i): x for i, x in enumerate(batch)}))


def pause(agent, scene, index, key, world=WORLD):
    """Called only at an update barrier. Tensor slices are copied without neighboring storage."""
    sl = slice(index*world, (index+1)*world)
    check(bool((scene.seed[sl] == key).all()), "identity at departure")
    def freeze(obj, fields):
        return {k: getattr(obj, k)[sl].detach().cpu().clone() for k in fields}
    return dict(seed=key, world=world, network=agent.snapshot(),
                scene=freeze(scene, TASK_STATE), plant=freeze(scene.p, PLANT_STATE))


def restore(agent, scene, index, key, record, world=WORLD):
    sl = slice(index*world, (index+1)*world)
    check(key == record["seed"] and world == record["world"], "identity at return")
    snapshot = record["network"]
    agent.actor.load_state_dict(snapshot["actor"])
    agent.critic.load_state_dict(snapshot["critic"])
    agent.opt.load_state_dict(snapshot["optimizer"])
    agent.gen.set_state(snapshot["rng"])
    agent.updates = snapshot["updates"]
    check(h.digest(agent.actor.state_dict()) == snapshot["actor_hash"] and
          all(int(slot["step"]) == 16*agent.updates for slot in agent.opt.state.values()), "restore clock")
    scene.seed[sl] = key
    for source, target, keys in ((record["scene"], scene, TASK_STATE), (record["plant"], scene.p, PLANT_STATE)):
        check(set(source) == set(keys), "saved state fields")
        for k in keys:
            out = getattr(target, k)[sl]
            check(source[k].shape == out.shape and source[k].dtype == out.dtype, "saved member")
            out.copy_(source[k])


def replace(scene, index, key, world=WORLD):
    sl = slice(index*world, (index+1)*world)
    mask = t.zeros(scene.n, dtype=t.bool, device=scene.dev)
    mask[sl] = True
    scene.seed[sl] = key
    scene.episode[sl] = -1
    scene.p.counts[sl] = 0
    scene.reset(mask)
    check(bool((scene.episode[sl] == 0).all()), "new episode")


def run(folder, keys, ms, updates, swap, factory=h.Agent):
    """One worker for one, two, three, four or six complete 1024-world policies."""
    check(updates in (16, 512) and len(set(keys)) == len(keys), "worker scope")
    check((not swap and len(keys) in (1, 2, 3, 4, 6)) or (swap and len(keys) == 6), "worker layout")
    t.set_num_threads(1)
    start = time.perf_counter()
    width = 4 if swap else len(keys)
    active = keys[:width]
    plant = Device(width*WORLD, ms)
    scene = (ActiveScene(plant, "spin", active[0], True) if width == 1 else SharedScene(plant, active))
    agents = [factory(plant.device, seed) for seed in active]
    results = {seed: dict(initial=h.digest(agent.actor.state_dict()), progress=[], saved={}, evidence={})
               for seed, agent in zip(active, agents, strict=True)}
    for k in keys:
        (folder/str(k)).mkdir(exist_ok=False)
    transfer = {}
    t.cuda.synchronize()
    init = time.perf_counter()-start
    times = dict(sampling=0., learning=0., audit=0., migration=0.)
    tick = 0
    final = 3*updates//2 if swap else updates
    path = folder/"swap.pt"
    sampled_times = []
    while tick < final:
        if swap and tick in (updates//2, updates):
            tic = time.perf_counter()
            if tick == updates//2:
                t.save({s: pause(agents[j], scene, j, s) for j, s in enumerate(keys[:2])}, path)
                transfer = dict(sha256=sha(path), bytes=path.stat().st_size)
                for i, s in enumerate(keys[4:]):
                    active[i] = s
                    replace(scene, i, s)
                    agents[i] = factory(plant.device, s)
                    results[s] = dict(initial=h.digest(agents[i].actor.state_dict()), progress=[], saved={}, evidence={})
            else:
                check(sha(path) == transfer["sha256"], "snapshot content")
                restored = t.load(path, map_location="cpu", weights_only=True)
                for i, s in enumerate(reversed(keys[:2]), 2):
                    active[i] = s
                    agents[i] = factory(plant.device, s)
                    restore(agents[i], scene, i, s, restored[s])
                del restored
            t.cuda.synchronize()
            times["migration"] += time.perf_counter()-tic
        a = time.perf_counter()
        batches = ([agents[0].collect(scene)] if width == 1 else collect(scene, agents))
        t.cuda.synchronize()
        b = time.perf_counter()
        learn = [net.update(batch) for net, batch in zip(agents, batches, strict=True)]
        t.cuda.synchronize()
        c = time.perf_counter()
        tick += 1
        for i, s in enumerate(active):
            agent = agents[i]
            u = agent.updates
            record = results[s]
            check(len(record["progress"])+1 == u == learn[i]["update"], "private clock")
            record["progress"].append(learn[i])
            if u in POINTS or u == 1 or u == updates or updates == 16:
                record["evidence"][u] = traces(agent, scene, i, batches[i])
            if u in POINTS or u == updates:
                snap = agent.snapshot()
                p = folder/str(s)/f"u{u}.pt"
                t.save(dict(snap, task="spin", seed=s, arm="motion", ms=ms), p)
                saved = t.load(p, map_location="cpu", weights_only=True)
                check(saved["actor_hash"] == h.digest(saved["actor"]) and
                      all(int(v["step"]) == u*16 for v in saved["optimizer"]["state"].values()), "weights")
                record["saved"][u] = dict(sha256=sha(p), actor=saved["actor_hash"])
            if u == updates:
                counts = plant.counts[i*WORLD:(i+1)*WORLD].sum(0).cpu().tolist()
                record["warnings"] = dict(zip(("capacity_or_invalid", "iterations", "line_search"), counts, strict=True))
                check(not counts[0], "capacity or invalid state")
                record["returned"] = time.perf_counter()
        del batches
        t.cuda.synchronize()
        d = time.perf_counter()
        times["sampling"] += b-a
        times["learning"] += c-b
        times["audit"] += d-c
        sampled_times.append(c-a)
        if tick % 16 == 0 or tick == final:
            print("shared", width, tick, [x.updates for x in agents], round(d-start, 3), flush=True)
    check(set(results) == set(keys) and all(len(rec["progress"]) == updates for rec in results.values()), "work")
    check(tick*width == updates*len(keys), "padding")
    evidence_points = {1, *POINTS} if updates == 512 else set(range(1, updates+1))
    check(all(set(rec["evidence"]) == evidence_points for rec in results.values()), "coverage")
    elapsed = time.perf_counter()-start
    write(folder/"done.json", dict(keys=keys, ms=ms, width=width, updates=updates, records=results,
                                  inside_s=elapsed, init_s=init, phases=times, transfer=transfer,
                                  steady=sum(sampled_times[1:])/(len(sampled_times)-1),
                                  peak_torch=t.cuda.max_memory_allocated(), world_decisions=tick*width*WORLD*32))
