"""Deterministic common thresholds and per-learner bounded rounding of Go2 votes."""
from __future__ import annotations

from hashlib import blake2s
from operator import index
from typing import Sequence


SEED = 20261220
WIDTH = 512
REVERSE4 = tuple(int(f"{i:04b}"[::-1], 2) for i in range(16))


def thresholds(block: int, seed: int = SEED) -> tuple[int, ...]:
    """One 16-action block. Compare integer votes with the returned values in 1..512."""
    # A digital shift of the bit-reversed order preserves dyadic stratification.
    # The other 16 bytes jitter within each stratum. No global RNG state or lane IDs.
    key = f"RoboFidelity.clock20.v1/{index(seed)}/{index(block)}".encode("ascii")
    bits = blake2s(key, digest_size=17).digest()
    return tuple(1 + 32 * (r ^ (bits[0] & 15)) + (b & 31)
                 for r, b in zip(REVERSE4, bits[1:]))


def gray_thresholds(block: int, seed: int = SEED) -> tuple[int, ...]:
    """Stratify 16 aligned samples at each stride in 1, 2, 4, 8, 16, 32."""
    key = f"RoboFidelity.cross.v1/{index(seed)}/{index(block) // 32}".encode("ascii")
    shift = blake2s(key, digest_size=1).digest()[0] & 15
    gray = (block ^ (block >> 1)) & 15
    return tuple(32 * (REVERSE4[j ^ gray] ^ shift) + 1 + ((v - 1) % 32)
                 for j, v in enumerate(thresholds(block, seed)))


class PublicClock:
    """One call per absolute action. Keep this object across rollout boundaries.

    debt[i] = sum(votes[i]) - 512 * count(high[i]). A positive value is owed.
    The default absolute cap is two high actions, even for adaptive inputs.
    Lanes align on logical time. To regroup live lanes, carry their own debt
    and the same absolute tick, seed and bound into the next group.
    """

    _thresholds = staticmethod(thresholds)

    def __init__(self, lanes: int, *, seed: int = SEED, bound: int = 2,
                 tick: int = 0, debt: Sequence[int] | None = None,
                 forced: Sequence[int] | None = None):
        self.lanes, self.seed = index(lanes), index(seed)
        self.limit = index(bound) * WIDTH
        self.tick = index(tick)
        if self.lanes < 1 or self.tick < 0 or self.limit < WIDTH:
            raise ValueError("positive lane count and bound, nonnegative tick required")
        if self.tick and debt is None:
            raise ValueError("resumption requires per-lane debt")
        self.debt = [0] * self.lanes if debt is None else list(map(index, debt))
        self.forced = [0] * self.lanes if forced is None else list(map(index, forced))
        if (len(self.debt) != self.lanes or len(self.forced) != self.lanes
                or any(abs(d) > self.limit for d in self.debt)
                or any(f < 0 or f > self.tick for f in self.forced)):
            raise ValueError("invalid per-lane state")
        self._block = self._thresholds(self.tick // 16, self.seed)

    def step(self, votes: Sequence[int]) -> list[bool]:
        """Use one public proposal, overriding it only to keep each debt in bounds."""
        counts = list(map(index, votes))
        if len(counts) != self.lanes or any(v < 0 or v > WIDTH for v in counts):
            raise ValueError("expected one vote count in [0,512] per lane")
        threshold = self._block[self.tick % 16]
        fine = []
        for i, v in enumerate(counts):
            owed = self.debt[i] + v
            proposal = v >= threshold
            high = owed > self.limit or (proposal and owed - WIDTH >= -self.limit)
            self.debt[i] = owed - WIDTH * high
            self.forced[i] += high != proposal
            fine.append(high)
        self.tick += 1
        if self.tick % 16 == 0:
            self._block = self._thresholds(self.tick // 16, self.seed)
        return fine


class GrayClock(PublicClock):
    """Use Gray-code shifts across blocks and keep the same private debt rule."""

    _thresholds = staticmethod(gray_thresholds)
