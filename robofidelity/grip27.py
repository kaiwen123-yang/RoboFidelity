"""A learner-local comparison of two imperfect hand training clocks against a third reference."""
from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

from tools.rf_pool import check

FEATURES = ("x", "y", "z", "r", "cube_v", "vertical", "lateral_spin", "spin", "joint_limit",
            "joint_rate", "age", "settling", "tip_count", "support", "current_impulse", "delta",
            "effort", "noise", "mean_action", "value")
COLUMNS = ("risk", "benefit")


def rng(t, key, age, window, channel):
    return t.Generator().manual_seed(920000000000 + key*100000 + age*100 + window*4 + channel)


def private_mask(scores, quota):
    import torch as t
    check(scores.ndim == 1 and 0 < quota < len(scores) and bool(t.isfinite(scores).all()), "private scores")
    order = t.argsort(scores, descending=True, stable=True)
    flags = t.zeros_like(scores, dtype=t.bool)
    flags[order[:quota]] = True
    return flags


class Plant:
    """One physical state per world. Dispatch unchanged native steps on structurally identical models."""
    def __init__(self, native):
        from robofidelity.platform26 import hand_model
        self.p = native
        self.models = {1:native.m, 2:hand_model(2), 5:hand_model(5)}
        self.mj = native.mj
        self.spec = self.mj.mjtState.mjSTATE_INTEGRATION
        for k,m in self.models.items():
            check(abs(m.opt.timestep-.001*k) < 1e-10 and m.nq == native.m.nq and
                  m.nv == native.m.nv and m.nbody == native.m.nbody and m.ngeom == native.m.ngeom and
                  self.mj.mj_stateSize(m,self.spec) == self.mj.mj_stateSize(native.m,self.spec), "plant dimensions")

    def take(self, scene):
        import numpy as np
        from robofidelity.handshare26 import TASK_STATE
        state = np.empty((self.p.n, self.mj.mj_stateSize(self.p.m,self.spec)))
        for i,d in enumerate(self.p.ds):
            self.mj.mj_getState(self.p.m,d,state[i],self.spec)
        return (state, {k:getattr(scene,k).clone() for k in TASK_STATE},
                {k:getattr(self.p,k).clone() for k in ("q","v","touch","support")})

    def restore(self, scene, snapshot):
        state, task, plant = snapshot
        for i,d in enumerate(self.p.ds):
            self.mj.mj_resetData(self.p.m,d)
            self.mj.mj_setState(self.p.m,d,state[i],self.spec)
        for obj, fields in ((scene,task),(self.p,plant)):
            for k,v in fields.items():
                getattr(obj,k).copy_(v)

    @contextmanager
    def run(self, plan):
        import numpy as np
        n = self.p.n
        check(plan.ndim == 2 and plan.shape[1] == n and np.isin(plan, (1,2,5)).all(), "50 ms clock")
        original = self.p.step
        counts = {k:0 for k in self.models}
        codes = [None]*n
        cursor, tick = 0, 0

        def step_one(m, d, nstep):
            nonlocal cursor
            check(m is self.p.m and nstep == 50 and cursor < n and self.p.ds[cursor] is d, "world order")
            code = codes[cursor]
            self.mj.mj_step(self.models[code], d, nstep=50//code)
            counts[code] += 1
            cursor += 1

        def step(action, push):
            nonlocal cursor, tick, codes
            codes = plan[tick].tolist()
            cursor = 0
            with patch.object(self.p, "mj", SimpleNamespace(mj_step=step_one)):
                original(action,push)
            check(cursor == n, "skipped world")
            tick += 1
        with patch.object(self.p, "step", step):
            yield counts
        check(tick == len(plan) and not self.p.warnings and
              all(counts[k] == int((plan == k).sum()) for k in counts), "coverage or native warning")


def features(agent, scene, noise):
    """Everything visible no later than sampling the first action. Ignore contact bits on reset."""
    import torch as t
    from robofidelity import dex26 as h
    with t.no_grad():
        q, v = scene.p.q, scene.p.v
        center = q[:,16:19]-scene.grasp
        current = scene.observe()
        mu = agent.actor(current)
        sampled = (mu+h.STD*noise).tanh()
        active = scene.age > 0
        touches = sum(((scene.p.touch & (1<<j)) != 0).float() for j in range(4))*active
        impulse = ((scene.age == scene.start_push) | (scene.age == scene.start_push+50)).float()
        x = t.stack((*center.T, center.norm(dim=1), v[:,16:19].norm(dim=1), v[:,18],
                     v[:,19:21].norm(dim=1), v[:,21],
                     t.minimum(q[:,:16]-scene.jlo, scene.jhi-q[:,:16]).amin(1),
                     v[:,:16].abs().amax(1), scene.age.float()/100., (scene.age<h.SETTLE).float(),
                     touches, (scene.p.support & active).float(), impulse*scene.push.norm(dim=1),
                     (sampled-scene.last).norm(dim=1), sampled.norm(dim=1), noise.norm(dim=1),
                     mu.norm(dim=1), agent.critic(current).squeeze(1)),dim=1)
        check(x.shape == (scene.n, len(FEATURES)) and bool(t.isfinite(x).all()), "first-action inputs")
        return x


def estimate(agent, batch):
    """Same GAE, termination, warmup mask and per-policy normalization as hand PPO."""
    import torch as t
    from robofidelity import dex26 as h
    obs,raw,lp,value,reward,lost,done,boot,live = batch[:9]
    with t.no_grad():
        trace, adv = t.zeros_like(value[0]), t.zeros_like(value)
        for j in reversed(range(h.ROLLOUT)):
            trace = reward[j]+.99*boot[j]*(~lost[j])-value[j]+.99*.95*trace*(~done[j])
            adv[j] = trace
        check(bool(live.any()), "no eligible actions")
        norm = (adv-adv[live].mean())/(adv[live].std(unbiased=False)+1.e-8)
        features = agent.actor[:-1](obs)
        phi = t.cat((features, t.ones_like(value[:,:,None])), 2)
        return (phi*norm[:,:,None]*live[:,:,None]).double()


def targets(agent, banks, draws):
    import torch as t
    from robofidelity import dex26 as h
    from robofidelity.history27 import diagonal_energy
    check(set(banks) == {1,2,5}, "three native fidelities")
    with t.no_grad():
        ref = estimate(agent,banks[1])
        score = draws.double()/h.STD
        dim = (score.shape[2],ref.shape[2])
        weight = t.ones(dim, dtype=t.double)
        d = {k:diagonal_energy(score,estimate(agent, banks[k])-ref,weight,
                              h.ROLLOUT*len(ref[0])//4) for k in (2,5)}
        y = t.stack((d[5], d[5]-d[2]),1)
        check(bool(t.isfinite(y).all()), "label")
        return y


def basis(x):
    import torch as t
    return t.cat((x, x.square(), x[:,3:4]*x, x[:,13:14]*x, x[:,14:15]*x),dim=1)


def fit(x, y):
    import torch as t
    check(x.ndim == 3 and x.shape[-1] == len(FEATURES) and y.shape == (*x.shape[:2],2), "training rows")
    check(bool(t.isfinite(x).all() & t.isfinite(y).all() & (y[:,:,0]>=0).all()), "data")
    x = x.double()
    avg, sd = x.mean((0,1)), x.flatten(0,1).std(0).clamp_min(1.e-6)
    z = basis(((x.flatten(0,1)-avg)/sd).clamp(-5,5)).view(len(x), x.shape[1], -1)
    z = (z-z.mean(1,keepdim=True)).flatten(0,1)
    target = y.double()/y[:,:,0:1].mean(1,keepdim=True).clamp_min(1.e-12)
    target = (target-target.mean(1,keepdim=True)).flatten(0,1)
    weights = t.linalg.solve(z.T@z/len(z)+.03*t.eye(z.shape[1],dtype=t.double), z.T@target/len(z))
    check(bool(t.isfinite(weights).all()), "fit")
    return dict(features=list(FEATURES), outputs=list(COLUMNS), mean=avg.tolist(), sd=sd.tolist(),
                beta=weights.tolist())


def rank(x, model):
    import torch as t
    check(model["features"] == list(FEATURES) and model["outputs"] == list(COLUMNS), "model schema")
    mean, sd, beta = (t.tensor(model[k],dtype=t.double) for k in ("mean","sd","beta"))
    return basis(((x.double()-mean)/sd).clamp(-5,5))@beta


def simple(x, arm):
    if arm == "physical":
        return x[:,3]/.08 + .25*x[:,4] + .05*x[:,6]+.02*x[:,9]
    check(arm=="event", "simple rule")
    return (1.-x[:,13])*2.-.2*x[:,12]+.5*x[:,14]+.001*x[:,9]
