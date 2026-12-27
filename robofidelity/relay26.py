"""Matched requests in a real PPO rollout. No scoring or changes to the independent judge."""
from __future__ import annotations

from contextlib import nullcontext
from unittest.mock import patch

from robofidelity import checked26, exchange26, residual26, value26
from tools.rf_pool import check

SELECTORS = ("random", "event", "physical", *exchange26.OUTPUTS)
FIXED = ("high", "low", "periodic")
BACKENDS = ("original", "packed", "overlap", "general")


def check_schedule(counts, width):
    """World count need not be a multiple of the fallback launch width."""
    check(width > 0 and all(isinstance(x, int) and x >= 0 for x in counts), "replay counts")
    return tuple((n + width - 1) // width for n in counts)


def ranks(sim, p, cmd, z, action):
    """One row per permanent identity. Only the already drawn current action is visible."""
    import torch as t
    if sim.rule == "random":
        return t.stack([t.rand(512, generator=t.Generator(device=p.device).manual_seed(
            63000000000+int(slot["seed"])*10000+int(slot["update"])), device=p.device) for slot in p.slot])
    ctrl = sim.neutral+sim.scale*action
    ctrl[:, ::3] += p.plan[:, 6, None]
    x = exchange26.features(sim.q, sim.v, ctrl.clamp(sim.lo, sim.hi), p.hist.hist, p.hist.last,
                            p.shape.held, cmd, p.clock, p.phase, p.gyro, p.plan[:, 6], p.plan[:, 5],
                            p.last, action, sim.jlo, sim.jhi, z.reshape(-1, 12), 448)
    if sim.rule in exchange26.OUTPUTS:
        scores = exchange26.predict(x, sim.fit)[:, exchange26.OUTPUTS.index(sim.rule)]
    else:
        scores = value26.rank(x, sim.rule)
    return scores.reshape(p.s, p.w)


class Relay(checked26.Checked):
    """Use the original checked solver. Split the replay into disjoint high and low streams."""
    def __init__(self, pool, backup, lib, source, route, rule, low_dt, fit, backend, setting="strict"):
        import torch as t
        from tools import rf_wide as wide
        check(backend in BACKENDS and rule in (*SELECTORS, *FIXED), "method")
        self.backend = backend
        self.setting = setting
        self.queued = []
        self.calls = []
        self.events = []
        self.ready = False
        self.branch = t.cuda.Stream()
        self.wp_branch = backup.wp.stream_from_torch(self.branch)
        # The no-special-kernel control uses two full ordinary engines, with no unused model.
        if backend == "general":
            check(rule in SELECTORS and backup.n*4 == pool.n, "full generic capacities")
            plant = wide.Plant
            with patch.object(wide, "Plant", lambda n, args, dev: plant(3*n, args, dev)), \
                 patch.object(checked26, "Solver", lambda *args: None):
                super().__init__(pool, backup, lib, source, route, rule, low_dt, fit)
        else:
            with patch.object(checked26, "Solver",
                              lambda lib, src, n: residual26.Extended(lib, src, n, self.setting)):
                super().__init__(pool, backup, lib, source, route, rule, low_dt, fit)
        self.padding = {k: t.ones(g.n, dtype=t.bool, device=pool.device) for k, g in self.general.items()}
        self.previous = None
        self.audit_high = None
        self.durations = []

    def choose(self, p, j, cmd, z, action):
        import torch as t
        if self.rule in FIXED:
            super().choose(p, j, cmd, z, action)
            return
        if j == 0:
            start, end = t.cuda.Event(enable_timing=True), t.cuda.Event(enable_timing=True)
            start.record()
            scores = ranks(self, p, cmd, z, action)
            self.ready = t.isfinite(scores).all()
            mask = exchange26.score_mask(scores)
            self.sub.copy_(t.where(mask.flatten(), 10, self.low))
            self.audit_high = self.sub.clone()
            self.previous = [int(slot["seed"]) for slot in p.slot]
            end.record()
            self.durations.append((start, end))
        check(self.previous == [int(slot["seed"]) for slot in p.slot], "identity changed during rollout")
        self.pre = self.sub.clone()

    def fallback(self, ids, backup, action, bias, down):
        """Checked.step calls this once per registered tier, including an empty tier after a hit."""
        if self.backend == "original":
            self.calls.append((backup.sub, len(ids), backup.n))
            return super().fallback(ids, backup, action, bias, down)
        self.queued.append((ids, backup))
        if len(self.queued) == len(self.general):
            self.dispatch(action, bias, down)

    def _run(self, ids, backup, action, bias, down):
        import torch as t
        issues = []
        if not len(ids):
            return issues
        soft = int(backup.mw.OverflowType.ITERATIONS | backup.mw.OverflowType.LS_ITERATIONS)
        for picked in ids.split(backup.n):
            n = len(picked)
            # The unused tail is reset exactly like the historical padded replay. Fixed-size
            # full-tensor copies avoid synchronizing on a boolean scatter between launches.
            backup.mask.copy_(self.padding[backup.sub])
            backup.mw.reset_data(backup.model, backup.data, backup.mask_wp)
            backup.q.copy_(backup.q0)
            backup.v.copy_(backup.v0)
            backup.wrench.zero_()
            for k, value in backup.carry().items():
                value[:n].copy_(getattr(self, k).index_select(0, picked))
            def pad(x):
                y = x.index_select(0, picked)
                if n == backup.n:
                    return y
                out = x.new_zeros((backup.n, *x.shape[1:]))
                out[:n].copy_(y)
                return out
            backup.step(pad(action), pad(bias), pad(down))
            issues.append(((backup.over.long() & ~soft) != 0).any())
            issues.append((backup.u[:n] != self.u.index_select(0, picked)).any())
            for dest, src in ((self.next_q, backup.q), (self.next_v, backup.v),
                              (self.next_warm, backup.warm), (self.over, backup.over)):
                dest.index_copy_(0, picked, src[:n])
            for dest, src in ((self.xy, backup.xy), (self.pos, backup.pos), (self.trace, backup.trace)):
                dest.index_copy_(1, picked, src[:, :n])
        return issues

    def dispatch(self, action, bias, down):
        import torch as t
        # Both lists were formed before starting either replay. Their disjoint write sets
        # come from equality with different per-world substep counts.
        check(len(self.queued) == len(self.general) and
              [b.sub for _, b in self.queued] == list(self.general), "tier order")
        checks = []
        main = t.cuda.current_stream()
        concurrent = (self.backend in ("overlap", "general") and len(self.queued) == 2
                      and all(len(ids) > 0 for ids, _ in self.queued))
        if concurrent:
            self.branch.wait_stream(main)
        for idx, (ids, backup) in enumerate(self.queued):
            self.calls.append((backup.sub, len(ids), backup.n))
            # Submit the longer high path first. Torch and Warp must point to the same stream.
            side = concurrent and idx == 0
            cuda = t.cuda.stream(self.branch) if side else nullcontext()
            wp_ctx = (backup.wp.ScopedStream(self.wp_branch, sync_enter=False, sync_exit=False)
                      if side else nullcontext())
            with cuda, wp_ctx:
                checks.extend(self._run(ids, backup, action, bias, down))
        if concurrent:
            main.wait_stream(self.branch)
        if checks:
            check(not bool(t.stack(checks).any()), "generic capacity, invalid state, or altered control")
        self.queued.clear()

    def step(self, action, bias, down):
        import torch as t
        if self.backend != "general":
            super().step(action, bias, down)
            check(not self.queued, "replay did not rejoin")
            return
        check(self.pre is not None and self.rule in SELECTORS, "requests")
        goal = self.neutral + self.scale*action
        goal[:, ::3] += bias[:, None]
        self.u.copy_(goal.clamp(self.lo, self.hi))
        self.wrench[:, self.trunk, 2] = -down
        self.over.zero_()
        self.next_q, self.next_v, self.next_warm = (v.clone() for v in (self.q, self.v, self.warm))
        self.queued = [(t.nonzero(self.sub == k).flatten(), b) for k, b in self.general.items()]
        if getattr(self, "private_quota", None) is None:
            check(all(len(ids) == b.n for ids, b in self.queued), "full generic split")
        else:
            # The same padded replay handles an incomplete or oversized private request group.
            check(sum(len(ids) for ids, _ in self.queued) == self.n, "generic coverage")
        self.dispatch(action, bias, down)
        self.q.copy_(self.next_q)
        self.v.copy_(self.next_v)
        self.warm.copy_(self.next_warm)
        self.time += .02
        self.ledger.append((self.pre, t.full_like(self.sub, 32), t.zeros_like(self.sub), self.over.clone()))
        self.pre = None

    def audit(self):
        import torch as t
        if self.rule in SELECTORS:
            check(bool(self.ready) and len(self.durations) == 1 and
                  t.equal(t.stack([z[0] for z in self.ledger]), self.audit_high.expand(32, -1)),
                  "score or persistent roster")
        ledger = self.ledger
        stats = super().audit()
        stats["tier"] = {}
        req = t.stack([row[0] for row in ledger])
        flags = t.stack([row[1] for row in ledger])
        for tier, backup in self.general.items():
            calls = [n for k, n, _ in self.calls if k == tier]
            dist = ((req == tier) & (flags != 0)).sum(1).tolist()
            check([n for n in calls if n] == [n for n in dist if n], "dropped replay")
            stats["tier"][str(tier)] = dict(requested=sum(dist), trigger=sum(n > 0 for n in dist),
                                            launches=sum(check_schedule(dist, backup.n)),
                                            peak=max(dist), capacity=backup.n)
        stats["both"] = int((((req == 10) & (flags != 0)).any(1) &
                             ((req == self.low) & (flags != 0)).any(1)).sum())
        stats["selector_ms"] = sum(a.elapsed_time(b) for a, b in self.durations)
        self.calls.clear()
        self.durations.clear()
        if self.solver is not None:
            # Avoid a growing diagnostic history when using the instrumented solver.
            stats["caps"] = self.solver.summary()
        else:
            stats.update(generic_only=True, attempts=0)
        return stats
