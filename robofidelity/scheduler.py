"""A synchronous CPU reference for quota selection, bucketing and keyed scatter.

No simulation, PPO update, GPU kernel, or performance claim is implicit here.
Callers supply scores and a side-effect-free batch evaluator.  Run with
python -B -m robofidelity.scheduler for an executable counterexample.
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import asdict, dataclass
from numbers import Real
from typing import Callable, Generic, Iterable, Literal, TypeVar

Key = tuple[str, int]          # (policy ID, local world ID)
Risk = tuple[str, int, float]
Precision = Literal["coarse", "fine"]
T = TypeVar("T")
_SCHEMA = "robofidelity.budget.v1"
_RULE = "binary64_desc_then_world_id_asc"


def _name(x: str, field: str) -> None:
    if not isinstance(x, str) or not x or x != x.strip():
        raise ValueError(f"{field} must be a nonempty, unpadded string")


def _count(x: int, field: str, minimum: int = 0) -> None:
    if type(x) is not int or x < minimum:
        raise ValueError(f"{field} must be an integer >= {minimum}")


@dataclass(frozen=True)
class PolicyBudget:
    policy_id: str
    model_id: str
    world_count: int
    fine_quota: int

    def __post_init__(self) -> None:
        _name(self.policy_id, "policy_id")
        _name(self.model_id, "model_id")
        _count(self.world_count, "world_count", 1)
        _count(self.fine_quota, "fine_quota")
        if self.fine_quota > self.world_count:
            raise ValueError("fine_quota exceeds world_count")


@dataclass(frozen=True)
class Batch:
    model_id: str
    precision: Precision
    keys: tuple[Key, ...]


@dataclass(frozen=True)
class RetryFine:
    """Return this instead of a value when the coarse result is unusable."""

    reason: str

    def __post_init__(self) -> None:
        _name(self.reason, "reason")


@dataclass(frozen=True)
class Result(Generic[T]):
    value: T
    planned: Precision
    used: Precision
    fallback_reason: str | None = None


def _pack(groups: dict[tuple[str, Precision], list[Key]], limit: int | None) -> tuple[Batch, ...]:
    batches = []
    for model_id, precision in sorted(groups):
        keys = sorted(groups[model_id, precision])
        width = limit or len(keys)
        for start in range(0, len(keys), width):
            batches.append(Batch(model_id, precision, tuple(keys[start:start + width])))
    return tuple(batches)


class Scheduler:
    """One synchronous group. Ranking never pools scores across policies."""

    def __init__(self, budgets: Iterable[PolicyBudget], *, actions_per_update: int = 32):
        _count(actions_per_update, "actions_per_update", 1)
        self._budgets = {}
        for b in budgets:
            if b.policy_id in self._budgets:
                raise ValueError(f"duplicate policy {b.policy_id!r}")
            self._budgets[b.policy_id] = b
        if not self._budgets:
            raise ValueError("at least one policy required")
        self._actions_per_update = actions_per_update
        self._updates = 0
        self._actions = 0
        self._busy = False

    @property
    def completed_updates(self) -> int:
        return self._updates

    @property
    def actions_in_update(self) -> int:
        return self._actions

    def plan(self, risks: Iterable[Risk], *, max_batch_size: int | None = None) -> tuple[Batch, ...]:
        """Pure plan. Require exactly one finite score per canonical world."""
        if max_batch_size is not None:
            _count(max_batch_size, "max_batch_size", 1)
        scores: dict[str, dict[int, float]] = {p: {} for p in self._budgets}
        for pid, wid, risk in risks:
            _name(pid, "policy_id")
            if pid not in self._budgets:
                raise ValueError(f"unknown policy {pid!r}")
            _count(wid, "world_id")
            if wid >= self._budgets[pid].world_count or wid in scores[pid]:
                raise ValueError(f"invalid or duplicate world {(pid, wid)}")
            if isinstance(risk, bool) or not isinstance(risk, Real):
                raise ValueError("risk must be real")
            try:
                score = float(risk)
            except OverflowError as exc:
                raise ValueError("risk out of binary64 range") from exc
            if not math.isfinite(score):
                raise ValueError(f"non-finite risk at {(pid, wid)}")
            scores[pid][wid] = score

        groups: dict[tuple[str, Precision], list[Key]] = defaultdict(list)
        for pid, budget in self._budgets.items():
            values = scores[pid]
            if len(values) != budget.world_count:
                raise ValueError(f"incomplete world set for {pid!r}")
            order = sorted(values, key=lambda i: (-values[i], i))
            for rank, wid in enumerate(order):
                tier: Precision = "fine" if rank < budget.fine_quota else "coarse"
                groups[budget.model_id, tier].append((pid, wid))
        return _pack(groups, max_batch_size)

    def step(
        self,
        risks: Iterable[Risk],
        solve: Callable[[Batch], Iterable[tuple[Key, T | RetryFine]]],
        *,
        max_batch_size: int | None = None,
    ) -> dict[str, tuple[Result[T], ...]]:
        """Stage one action. Only successful, complete scatters advance the clock.

        solve must read the same immutable pre-action state on a retry. The
        caller owns state updates and must not mutate live state in solve.
        """
        if self._busy or self._actions == self._actions_per_update:
            raise RuntimeError("finish the pending step or commit the update first")
        self._busy = True
        try:
            staged: dict[Key, Result[T]] = {}
            retry_groups: dict[tuple[str, Precision], list[Key]] = defaultdict(list)
            retries: dict[Key, str] = {}

            def evaluate(batch: Batch) -> None:
                pending = set(batch.keys)
                for key, value in solve(batch):
                    if (type(key) is not tuple or len(key) != 2 or type(key[0]) is not str
                            or type(key[1]) is not int or key not in pending):
                        raise ValueError(f"unexpected or repeated solver output {key!r}")
                    pending.remove(key)
                    if isinstance(value, RetryFine):
                        if batch.precision == "fine":
                            raise RuntimeError(f"fine solve failed for {key}: {value.reason}")
                        retries[key] = value.reason
                        retry_groups[batch.model_id, "fine"].append(key)
                    else:
                        reason = retries.get(key)
                        planned: Precision = "coarse" if reason is not None else batch.precision
                        staged[key] = Result(value, planned, batch.precision, reason)
                if pending:
                    raise ValueError(f"missing solver output for {min(pending)}")

            for batch in self.plan(risks, max_batch_size=max_batch_size):
                evaluate(batch)
            for batch in _pack(retry_groups, max_batch_size):
                evaluate(batch)
            restored = {
                pid: tuple(staged[pid, w] for w in range(self._budgets[pid].world_count))
                for pid in sorted(self._budgets)
            }
            self._actions += 1
            return restored
        finally:
            self._busy = False

    def commit_update(self) -> None:
        """Caller signals completion of a full update. No learner runs here."""
        if self._busy or self._actions != self._actions_per_update:
            raise RuntimeError("incomplete update")
        self._actions = 0
        self._updates += 1

    def checkpoints(self) -> dict[str, str]:
        """Return portable per-policy scheduling metadata at update boundaries."""
        if self._busy or self._actions:
            raise RuntimeError("checkpoint requires a committed update boundary")
        return {
            pid: json.dumps(
                dict(schema=_SCHEMA, rule=_RULE, budget=asdict(self._budgets[pid]),
                     actions_per_update=self._actions_per_update, completed_updates=self._updates),
                sort_keys=True, separators=(",", ":"),
            ) for pid in sorted(self._budgets)
        }

    @classmethod
    def resume(cls, records: Iterable[str]) -> Scheduler:
        """Regroup policies with the same completed update and rollout length."""
        budgets = []
        clock = None
        fields = {"schema", "rule", "budget", "actions_per_update", "completed_updates"}
        for record in records:
            row = json.loads(record)
            if (not isinstance(row, dict) or set(row) != fields or row["schema"] != _SCHEMA
                    or row["rule"] != _RULE or not isinstance(row["budget"], dict)):
                raise ValueError("incompatible budget checkpoint")
            _count(row["actions_per_update"], "actions_per_update", 1)
            _count(row["completed_updates"], "completed_updates")
            candidate = (row["actions_per_update"], row["completed_updates"])
            if clock is not None and clock != candidate:
                raise ValueError("checkpoints have different update clocks")
            clock = candidate
            try:
                budgets.append(PolicyBudget(**row["budget"]))
            except TypeError as exc:
                raise ValueError("invalid checkpoint budget") from exc
        if clock is None:
            raise ValueError("no checkpoints supplied")
        result = cls(budgets, actions_per_update=clock[0])
        result._updates = clock[1]
        return result


def demo() -> dict:
    """A global top-2 loses policy A's slot when only B's scores change."""
    a = [("A", 0, 3.), ("A", 1, 1.)]
    b = [("B", 0, 2.), ("B", 1, 0.)]
    harder = [("B", 0, 5.), ("B", 1, 4.)]
    scheduler = Scheduler([PolicyBudget(p, "go2", 2, 1) for p in ("A", "B")],
                          actions_per_update=1)
    global_a, local_a = [], []
    for rows in (a + b, harder + a):
        ranked = sorted(rows, key=lambda r: (-r[2], r[0], r[1]))
        global_a.append([i for p, i, _ in ranked[:2] if p == "A"])
        out = scheduler.step(rows, lambda batch: [(k, k) for k in reversed(batch.keys)])
        local_a.append([i for i, v in enumerate(out["A"]) if v.used == "fine"])
        scheduler.commit_update()
        scheduler = Scheduler.resume(reversed(list(scheduler.checkpoints().values())))
    return dict(scope="CPU scheduling example, identity solver", global_A=global_a,
                per_policy_A=local_a, completed_updates=scheduler.completed_updates)


if __name__ == "__main__":
    print(json.dumps(demo(), indent=2))
