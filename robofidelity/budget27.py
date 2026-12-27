"""Policy-local demand and measured execution costs. No training-time access to another roster."""
from __future__ import annotations

import math

from tools.rf_pool import check
from robofidelity import router27, exchange26, history27, value26

OPTIONS = (64, 128, 256)
AGES = (64, 256, 448)


def age_key(u):
    return min(AGES, key=lambda k: (abs(k-u), k))


def maximize(values, costs, price):
    """Tie order: best net utility, lowest cost, then smallest number of high requests."""
    check(len(values) == len(costs) == len(OPTIONS) and all(math.isfinite(x) for x in values)
          and all(math.isfinite(x) and x > 0 for x in costs), "finite, positive measured clocks")
    return max(range(len(OPTIONS)), key=lambda i: (values[i]-price*costs[i], -costs[i], -OPTIONS[i]))


def fit_price(values, costs):
    """Finite empirical budget, per-window private choices. A single multiplier gives a bound."""
    check(values and all(len(v) == 3 for v in values), "scores")
    baseline = costs[1]
    def at(price):
        ids = [maximize(v, costs, price) for v in values]
        benefit = sum(v[j] for v, j in zip(values, ids, strict=True))/len(values)
        cost = math.fsum(costs[j] for j in ids)/len(values)
        return dict(price=price, benefit=benefit, time=cost, limit=baseline,
                    dual=benefit+price*(baseline-cost), histogram=[ids.count(i) for i in range(3)])
    lo, hi = 0., 1.
    if at(0.)["time"] <= baseline+1e-12:
        return at(0.)
    while at(hi)["time"] > baseline+1e-12:
        hi *= 2.
        check(hi < 1.e16, "no feasible cutoff")
    for _ in range(60):
        mid = (hi+lo)/2
        if at(mid)["time"] <= baseline+1e-12:
            hi = mid
        else:
            lo = mid
    return at(hi)


def fractions(scores):
    """Use the inferred centered label plus its reference mean of one, clipped only below zero."""
    import torch as t
    check(scores.ndim == 2 and scores.shape[1] == 512, "policy-local 512-world scores")
    if not scores.is_floating_point():
        raise ValueError("real scores required")
    mass = (scores.double()+1.).clamp_min(0.)
    indices = t.argsort(scores, dim=1, descending=True, stable=True)
    prefix = mass.gather(1, indices).cumsum(1)
    selected = t.stack([prefix[:, k-1] for k in OPTIONS], 1)
    return selected/prefix[:, -1:].clamp_min(1e-12), indices


def allocate(scores, costs, price, rule, alternate=None):
    """Prices are in proxy benefit per second. Cost vectors may differ across learner ages."""
    import torch as t
    values, indices = fractions(scores)
    n = len(scores)
    check(costs.shape == values.shape and price.shape == (n, 1), "private prices")
    check(rule in ("priced", "event", "random", "fixed", "64", "128", "256"), "allocation rule")
    if rule in ("fixed", "64", "128", "256"):
        chosen = t.full((n,), 128 if rule == "fixed" else int(rule), device=scores.device, dtype=t.long)
    else:
        net = values-price*costs
        best = net.amax(1, keepdim=True)
        tied = t.where(net == best, costs, math.inf)
        code = tied.argmin(1)
        chosen = (64*2**code).long()
    if rule in ("event", "random"):
        check(alternate is not None and alternate.shape == scores.shape, "alternative scores")
        indices = t.argsort(alternate, dim=1, descending=True, stable=True)
    local = t.arange(512, device=scores.device)[None, :]
    mask = t.zeros_like(scores, dtype=t.bool).scatter_(1, indices, local < chosen[:, None])
    return mask, chosen, values


def private_order(sub):
    """Fix the 128 warp positions of each identity before combining the scalar tail."""
    import torch as t
    check(sub.ndim == 1 and len(sub) % 512 == 0, "policy count")
    n = len(sub)//512
    order = t.argsort(sub.reshape(n, 512), dim=1, descending=True, stable=True)
    order = order+512*t.arange(n, device=sub.device)[:, None]
    return t.cat((order[:, :128].reshape(-1), order[:, 128:].reshape(-1))).int()



def device_models(models, device):
    import torch as t
    return {age: (history27.tensor_model(item["model"], device),
                  t.tensor(item["costs"], device=device, dtype=t.float64),
                  t.tensor([item["price"]], device=device, dtype=t.float64))
            for age, item in models.items()}


class Demand(router27.Router):
    """Allocate on local identities. Never read joint contacts, public clocks or pending partners."""
    def __init__(self, pool, backup, lib, source, route, rule, low_dt, fit, *, backend, profile, setting, models):
        import torch as t
        check(low_dt == 1. and rule in ("priced", "event", "random", "fixed", "64", "128", "256"),
              "private method")
        # The parent uses 'event' as the persistent-selector protocol. choose below owns all scores.
        super().__init__(pool, backup, lib, source, route, "event", low_dt, None, backend=backend,
                         setting=setting, profile=profile)
        self.method = rule
        self.models = device_models(models, pool.device)
        self.solver.private_order = private_order
        self.private_quota = None
        self.tt = t

    def choose(self, p, j, cmd, z, action):
        t = self.tt
        if j == 0:
            start, end = t.cuda.Event(enable_timing=True), t.cuda.Event(enable_timing=True)
            start.record()
            ctrl = self.neutral+self.scale*action
            ctrl[:, ::3] += p.plan[:, 6, None]
            x = exchange26.features(self.q, self.v, ctrl.clamp(self.lo, self.hi), p.hist.hist, p.hist.last,
                                    p.shape.held, cmd, p.clock, p.phase, p.gyro, p.plan[:, 6], p.plan[:, 5],
                                    p.last, action, self.jlo, self.jhi, z.reshape(-1, 12), 0)
            scores, clocks, prices, ages = [], [], [], []
            for obs, info in zip(x.split(512), p.slot, strict=True):
                age = age_key(info["update"])
                model, cost, price = self.models[age]
                obs[:, 13] = age/512.
                scores.append(exchange26.predict(obs, model)[:, 0])
                clocks.append(cost)
                prices.append(price)
                ages.append(age)
            scores = t.stack(scores)
            costs = t.stack(clocks)
            price = t.stack(prices)
            alt = None
            if self.method == "event":
                alt = value26.rank(x, "event").reshape(p.s, 512)
            if self.method == "random":
                alt = t.stack([t.rand(512, device=p.device, generator=t.Generator(device=p.device).manual_seed(
                    63000000000+int(sl["seed"])*10000+int(sl["update"]))) for sl in p.slot])
            self.ready = t.isfinite(scores).all() & t.isfinite(costs).all() & t.isfinite(price).all()
            mask, quota, self.gains = allocate(scores, costs, price, self.method, alt)
            self.ages = ages
            self.private_quota = quota
            self.sub.copy_(t.where(mask.flatten(), 10, self.low))
            self.audit_high = self.sub.clone()
            self.previous = [int(s["seed"]) for s in p.slot]
            end.record()
            self.durations.append((start, end))
        check(self.previous == [int(s["seed"]) for s in p.slot], "identity within rollout")
        self.pre = self.sub.clone()

    def audit(self):
        rec = super().audit()
        sizes = self.private_quota.tolist()
        check(all(q in OPTIONS for q in sizes) and rec["high"] == 32*sum(sizes), "quota identity")
        return dict(**rec, quota=sizes, ages=self.ages, gains=self.gains.cpu().tolist())


class General(router27.relay26.Relay):
    """Same private rule and prices, both tiers through the official, padded replay only."""
    choose = Demand.choose

    def __init__(self, pool, backup, lib, source, route, rule, low_dt, fit, *, models):
        import torch as t
        super().__init__(pool, backup, None, source, route, "event", low_dt, None, backend="general")
        self.method = rule
        self.models = device_models(models, pool.device)
        self.private_quota = None
        self.tt = t

    def audit(self):
        calls = list(self.calls)
        rec = super().audit()
        for tier, info in rec["tier"].items():
            table = router27.accounting([(n, c) for k, n, c in calls if str(k) == tier])
            check(table["requested"] == info["requested"] and table["launches"] == info["launches"],
                  "official replay coverage")
            info.update(table)
        quota = self.private_quota.tolist()
        check(rec["high"] == 32*sum(quota) and rec["general"] == self.n*32, "generic workload")
        return dict(**rec, quota=quota, ages=self.ages, gains=self.gains.cpu().tolist())
