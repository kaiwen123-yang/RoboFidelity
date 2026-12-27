"""Protected replay with two preallocated capacities per active precision. No new collision exclusions."""
from __future__ import annotations

import copy
from unittest.mock import patch

from robofidelity import relay26, residual26
from tools.rf_pool import check

# Only Newton tolerance changes. Keep the original conservative arrival-at-cap condition.
NUMERICS = dict(strict=residual26.CASES["strict"], seven=(30, 1.e-7, 1.e-7, -1.))
PROFILES = {"small": (128,), "two": (128, 512)}


def dispatch_capacity(count, capacities):
    check(isinstance(count, int) and count >= 0 and capacities in PROFILES.values(), "capacity")
    for n in capacities:
        if count <= n:
            return n
    return capacities[-1]


def accounting(calls):
    tot = sum(n for n, _ in calls)
    launches = sum((n+cap-1)//cap for n, cap in calls)
    slots = sum(((n+cap-1)//cap)*cap for n, cap in calls)
    return dict(launches=launches, requested=tot, slots=slots, padding=slots-tot,
                large_batches=sum((n+cap-1)//cap for n, cap in calls if cap == 512))


class Router(relay26.Relay):
    def __init__(self, pool, *args, profile, setting, **kwargs):
        import torch as t
        from tools import rf_wide
        check(setting in NUMERICS and profile in PROFILES and kwargs["backend"] == "overlap", "profile")
        with patch.dict(residual26.CASES, {setting: NUMERICS[setting]}):
            super().__init__(pool, *args, setting=setting, **kwargs)
        self.profile = profile
        self.resources = {}
        for k, engine in self.general.items():
            check(engine.n == 128 and engine.sub == k, "base bucket profile")
            bank = {128: (engine, self.padding[k])}
            self.resources[k] = bank
            if profile == "two":
                a = copy.copy(pool.a)
                a.dt = 2./k
                larger = rf_wide.Plant(512, a, pool.device)
                check(larger.sub == k, "precision changed")
                bank[512] = (larger, t.ones(512, dtype=t.bool, device=pool.device))

    def dispatch(self, action, bias, down):
        # No ranking here. Each request is tagged and private before the dispatcher sees its ID.
        for i, (ids, template) in enumerate(self.queued):
            k = template.sub
            cap = dispatch_capacity(len(ids), PROFILES[self.profile])
            device, tail = self.resources[k][cap]
            self.padding[k] = tail
            self.queued[i] = (ids, device)
        super().dispatch(action, bias, down)

    def audit(self):
        calls = list(self.calls)
        r = super().audit()
        for k, stat in r["tier"].items():
            branch = [(n, cap) for sub, n, cap in calls if str(sub) == k]
            totals = accounting(branch)
            check(totals["requested"] == stat["requested"] and
                  all(cap == dispatch_capacity(n, PROFILES[self.profile]) for n, cap in branch), "bucket audit")
            # The parent reports the hypothetical static-128 count. Keep it as a comparison.
            stat["base_launches"] = stat.pop("launches")
            stat["capacities"] = list(PROFILES[self.profile])
            del stat["capacity"]
            stat.update(totals)
        return r
