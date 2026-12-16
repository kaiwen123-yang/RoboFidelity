"""Static dense elliptic on-chip eligibility check at MJWarp 8748ed3e.

This mirrors selected guards, never changes dispatch and never calls CUDA.
Assumptions: CUDA Newton, dense elliptic, 16-byte aligned contiguous Jacobian
rows, no sleep, islands, capstan, proximal, skip mask or discrete integrator,
and a nonzero iteration budget. Runtime profiling is still required.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
import json


@dataclass(frozen=True)
class Estimate:
    nv: int
    njmax: int
    flags: int
    padded: int
    jacobian_rows: int
    value_rows: int
    capacity_limit: int
    blockers: tuple[str, ...]


def dense_elliptic(nv: int, njmax: int, flags: int) -> Estimate:
    """Evaluate the 32-thread candidate only, within its supported domain."""
    if type(nv) is not int or not 1 <= nv <= 32:
        raise ValueError("this estimate only models the one-warp path, 1 <= nv <= 32")
    if type(njmax) is not int or njmax < 1:
        raise ValueError("expected a positive constraint capacity")
    if type(flags) is not int or flags not in range(8):
        raise ValueError("expected a three-bit MJWarp determinism mask")
    padded = (nv + 3) // 4 * 4
    capacity = (njmax + 3) // 4 * 4
    # 8192 bytes; half for 44-byte cone row values. Two staging groups of 4.
    values = min(capacity, (4096 // 44 // 4) * 4)
    scratch = 4 * (9 * padded + 4)
    remaining = 8192 - scratch
    rows = min(capacity, (remaining - 44 * values) // (4 * padded) // 4 * 4)
    if rows > values:
        rows = min(capacity, remaining // (4 * padded + 44) // 4 * 4)
    rows = max(rows, padded)
    values = max(values, rows)
    failures = []
    if njmax > 4 * values:
        failures.append("constraint capacity")
    if flags & 4:
        failures.append("ATOMICS excludes the megakernel")
    return Estimate(nv, njmax, flags, padded, rows, values, 4 * values, tuple(failures))


if __name__ == "__main__":
    print(json.dumps({"scope": "Go2 static estimate only; no runtime dispatch tested",
                      "upstream": "8748ed3e449fb3b8541b706fe42b5a438f8e7902",
                      "estimates": [asdict(dense_elliptic(18, 160, f)) for f in (0, 2, 3, 7)]},
                     indent=2))
