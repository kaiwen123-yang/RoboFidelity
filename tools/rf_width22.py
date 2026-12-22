"""Width interventions on the frozen wide trainer. No optimizer or simulator is patched on disk."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch as t

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import rf_wide as wide
from tools.rf_pool import check, write

SEEDS = list(range(978001, 978017))
TRACK = 8
W = 512


def stamp(x):
    a = x.detach().cpu().contiguous().numpy()
    return hashlib.sha256(str((a.shape, a.dtype)).encode() + a.tobytes()).hexdigest()


class Trace:
    """Preserve the first different observed field, not a guess about the failing instruction."""
    def __init__(self, ref=None):
        self.ref = ref
        self.cache = {}
        self.dig = hashlib.sha256()
        self.first = None
        self.changed = {}
        self.n = 0

    def take(self, key, x):
        a = x.detach().cpu().contiguous().numpy()
        if a.dtype.kind == 'f':
            check(np.isfinite(a).all(), "nonfinite: " + key)
        self.dig.update(str((key, a.shape, a.dtype)).encode())
        self.dig.update(memoryview(a).cast("B"))
        self.n += 1
        if self.ref is None:
            check(key not in self.cache, "duplicate trace")
            self.cache[key] = a.copy()
            return
        b = self.ref.cache[key]
        check((b.shape, b.dtype) == (a.shape, a.dtype), "shape drift")
        if a.tobytes() == b.tobytes():
            return
        self.changed[key.split("/", 1)[-1]] = self.changed.get(key.split("/", 1)[-1], 0)+1
        if self.first is None:
            bad = (a.view(np.uint8) != b.view(np.uint8)).reshape(-1, a.itemsize).any(1)
            idx = tuple(map(int, np.unravel_index(bad.argmax(), a.shape)))
            self.first = dict(field=key, index=idx, expected=b[idx].item(), actual=a[idx].item(),
                              expected_hex=b[idx].tobytes().hex(), actual_hex=a[idx].tobytes().hex(),
                              unequal=int(bad.sum()), maximum=float(abs(a.astype(float)-b).max()))

    def result(self):
        check(self.ref is not None and self.n == self.ref.n and self.n > 0, "coverage")
        equal = self.dig.digest() == self.ref.dig.digest()
        check(equal == (self.first is None), "trace disagreement")
        return dict(fields=self.n, exact=equal, first=self.first, changed=self.changed,
                    reference=self.ref.dig.hexdigest(), actual=self.dig.hexdigest())


def learner(dev, ids, rng, x, trace):
    k = len(ids)
    bank = wide.Bank(k, dev)
    gens = []
    for i, seed in enumerate(ids):
        g, _ = bank.assign(i, seed)
        g.set_state(rng[i])
        gens.append(g)
    sim = SimpleNamespace(scale=t.tensor([.18, .32, .4]*4, device=dev))
    obj = SimpleNamespace(sim=sim, bank=bank, gen=gens, device=dev, s=k, w=W)
    def flat(values):
        return t.cat([p[:TRACK].detach().reshape(TRACK, -1) for p in values], 1)
    trace.take("0/init", flat(bank.p))
    trace.take("0/rng", t.stack([g.get_state() for g in gens[:TRACK]]))
    # Capture the real learner's local variables before Adam, without reimplementing the loss.
    adam = bank.adam
    counter = 0

    def observe(grads):
        nonlocal counter
        counter += 1
        scope = sys._getframe(1).f_locals
        def emit(name, z):
            trace.take(f"{counter}/{name}", z[:TRACK])
        if counter == 1:
            for name in ("value", "adv", "orders"):
                emit(name, scope[name])
        for name in ("ids", "mu", "logp", "ratio", "policy", "critic", "predict", "bend", "loss"):
            emit(name, scope[name])
        emit("grad", flat(grads))
        norm = adam(grads)
        emit("clip_norm", norm)
        for name in ("m", "v", "p"):
            emit("adam_"+name, flat(getattr(bank, name)))
        return norm

    bank.adam = observe
    wide.Pool.learn(obj, x)
    check(counter == 32, "incomplete PPO")
    trace.take("32/rng", t.stack([g.get_state() for g in gens[:TRACK]]))
    trace.take("32/step", bank.step[:TRACK])
    return [stamp(flat(bank.p)[i]) for i in range(TRACK)]


def compare_learn(batch, rng, layouts):
    dev = batch[0].device
    check(batch[0].shape == (16, 32, W, 45) and len(rng) == 16, "fixed input size")
    ref = Trace()
    ref_final = learner(dev, SEEDS[:8], rng[:8], [z[:8].clone() for z in batch], ref)
    out = {}
    for layout in layouts:
        actual = Trace(ref)
        if layout == "native16":
            final = learner(dev, SEEDS, rng, batch, actual)
        else:
            final = learner(dev, SEEDS[:8], rng[:8], [z[:8].clone() for z in batch], actual)
            if layout == "tile8x2":
                learner(dev, SEEDS[8:], rng[8:], [z[8:].clone() for z in batch], Trace())
        row = actual.result()
        row["equal_final_networks"] = sum(a == b for a,b in zip(ref_final, final, strict=True))
        if layout == "native16":
            zero = Trace(ref)
            padded = [t.cat((z[:8], t.zeros_like(z[8:]))) for z in batch]
            learner(dev, SEEDS, rng, padded, zero)
            row["zero_partner_inputs"] = zero.result()
        out[layout] = row
    return dict(input_sha=[stamp(z) for z in batch], layouts=out)


def cpu_probe(root, dt):
    """Independent CPU-only diagnostic using real trajectories and the wide PyTorch update."""
    from tools import rf_cpu_lane as lane
    lane.bind(root/"libcpu")
    how = lane.physics(dt, engine=True)
    rows = []
    rng = []
    started = time.monotonic()
    plant = lane.Plant(W)
    for seed in SEEDS:
        actor = lane.Learner(seed=seed)
        job = lane.Task(W, seed, plant)
        g = t.Generator().manual_seed(seed+7)
        steps = job.rollout(actor, t.randn(32, W, 12, generator=g), how)
        rows.append([t.stack(z) for z in zip(*steps, strict=True)])
        rng.append(g.get_state())
        print("sampled", dt, seed, flush=True)
    batch = [t.stack(z) for z in zip(*rows, strict=True)]
    result = compare_learn(batch, rng, ("repeat8", "native16", "tile8x2"))
    result.update(dt=dt, seeds=SEEDS, seconds=time.monotonic()-started,
                  scope="CPU MuJoCo C and CPU Torch. No GPU timing or E12 credit.",
                  backend=[lane.mj.__version__, str(t.__version__)])
    write(root/("cpu-"+str(dt)+".json"), result)


def pool(k, dt, dest, start=0):
    a = SimpleNamespace(device="cuda", seeds=SEEDS[start:start+k], slots=k, worlds=W,
                        dt=dt, arm="width", tolerance=1e-8, integrator="euler",
                        determinism="constraint", iterations=0, soft_ms=0., stack="4.2.0",
                        allow_slow=False, nconmax=32)
    dest.mkdir(parents=True)
    p = wide.Pool(a, dest)
    for i in range(k):
        p.fill(i)
    return p


def collect(p):
    # Teacher-forced replay must include resets, bias and down forces, not only action.
    tape = []
    step, reset = p.sim.step, p.sim.reset
    def remember(action, bias, down):
        tape.append([v.clone() for v in (action, bias, down)] +
                    [t.zeros(p.n, dtype=t.bool, device=p.device)])
        step(action, bias, down)
    def restart(done):
        tape[-1][3].copy_(done)
        reset(done)
    p.sim.step, p.sim.reset = remember, restart
    try:
        x = p.rollout()
    finally:
        p.sim.step, p.sim.reset = step, reset
    check(len(tape) == 32, "action coverage")
    return x, [g.get_state() for g in p.gen], [t.stack(z) for z in zip(*tape, strict=True)]


def physics(p, tape, trace):
    s = p.sim
    def take(key, x):
        trace.take(key, x[:TRACK*W].reshape(TRACK, W, -1))
    for k, v in s.carry().items():
        take("start/"+k, v)
    for i, (action, bias, down, done) in enumerate(zip(*tape, strict=True), 1):
        s.step(action, bias, down)
        for h in range(10):
            for name, v in (("force", s.trace), ("pos", s.pos), ("xy", s.xy)):
                take(f"{i}/{h}/{name}", v[h])
        for k, v in s.carry().items():
            take(f"{i}/{k}", v)
        take(f"{i}/overflow", s.over)
        if bool(done.any()):
            s.reset(done)
            for k, v in s.carry().items():
                take(f"{i}/reset_{k}", v)


def gpu_run(job, dest):
    dt, layout = job["dt"], job["layout"]
    sources = [pool(8, dt, dest/f"source{i}", i*8) for i in range(2)]
    captured = [collect(p) for p in sources]
    rng = captured[0][1]+captured[1][1]
    if job['part'] == "learn":
        batch = [t.cat(v) for v in zip(captured[0][0], captured[1][0], strict=True)]
        r = compare_learn(batch, rng, [layout])
        return dict(input_sha=r["input_sha"], **r["layouts"][layout])
    tapes = [c[2] for c in captured]
    ref = Trace()
    physics(pool(8, dt, dest/"reference"), tapes[0], ref)
    actual = Trace(ref)
    if layout == "native16":
        tape = [t.cat(v, 1) for v in zip(*tapes, strict=True)]
        physics(pool(16, dt, dest/"wide"), tape, actual)
    else:
        physics(pool(8, dt, dest/"repeat"), tapes[0], actual)
        if layout == "tile8x2":
            physics(pool(8, dt, dest/"tile", 8), tapes[1], Trace())
    r = actual.result()
    if layout == "native16":
        zero = Trace(ref)
        empty = [t.cat((x, t.zeros_like(x)), 1) for x in tapes[0]]
        physics(pool(16, dt, dest/"pad"), empty, zero)
        r["zero_partner_inputs"] = zero.result()
    return dict(input_sha=[stamp(x) for tape in tapes for x in tape], **r)


if __name__ == "__main__":
    check(os.getenv("CODEX_HOOK")=="0" and os.getenv("CUDA_VISIBLE_DEVICES")=="-1", "CPU")
    t.set_num_threads(1)
    cpu_probe(Path(sys.argv[1]), float(sys.argv[2]))
