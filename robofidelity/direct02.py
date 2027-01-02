"""Go2: the 32-action signal baseline without tariff models or extra reference runs."""
from __future__ import annotations

from robofidelity import budget27, restore29, router27
from tools.rf_pool import check


class Direct(router27.Router):
    """Identical 128/512 requests to anchor30/signal. No pricing, fitting or judge access."""

    def __init__(self, pool, backup, lib, source, route, rule, low_dt, fit, *,
                 backend, profile, setting, models):
        import torch as t
        check(low_dt == 1. and rule == "priced" and models is None and fit is None,
              "direct mode has no tariff input")
        super().__init__(pool, backup, lib, source, route, "event", low_dt, None,
                         backend=backend, profile=profile, setting=setting)
        self.tt = t
        self.solver.private_order = budget27.private_order
        self.private_quota = t.full((pool.s,), 128, device=pool.device, dtype=t.long)

    def choose(self, p, j, cmd, z, action):
        t = self.tt
        if j == 0:
            start, end = t.cuda.Event(enable_timing=True), t.cuda.Event(enable_timing=True)
            start.record()
            signal = restore29.urgency(t, self, p, cmd)
            idx = t.argsort(signal, dim=1, descending=True, stable=True)[:, :128]
            mask = t.zeros_like(signal, dtype=t.bool).scatter_(1, idx, True)
            self.ready = t.isfinite(signal).all()
            self.sub.copy_(t.where(mask.flatten(), 10, self.low))
            self.audit_high = self.sub.clone()
            self.previous = [int(slot["seed"]) for slot in p.slot]
            end.record()
            self.durations.append((start, end))
        check(self.previous == [int(slot["seed"]) for slot in p.slot], "changed identity")
        self.pre = self.sub.clone()

    def audit(self):
        row = super().audit()
        check(self.setting == self.solver.setting == "seven", "protected solver")
        return dict(**row, quota=self.private_quota.tolist(), refresh_actions=32,
                    numeric=router27.NUMERICS[self.setting])
