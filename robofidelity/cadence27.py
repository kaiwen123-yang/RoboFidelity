"""Private, causal timing of the same 4096 fine world-actions within one 32-action Go2 update."""
from __future__ import annotations

import hashlib
from tools.rf_pool import check

BLOCK = 8
WINDOW = 32
WORLDS = 512
QUOTA = 128
ARMS = ("priority", "reverse", "rotate", "free", "coins", "phase")
BALANCED = ("priority", "reverse", "rotate")
PREDICTED = ("priority", "reverse", "free")


def select(arm, tick, seed, update, used, uniform, scores=None):
    """Only the current boundary is exposed. Ties always use the immutable local world index."""
    import numpy as np
    check(arm in ARMS and tick in range(0, WINDOW, BLOCK) and update >= 0 and
          used.shape == uniform.shape == (WORLDS,) and used.dtype == np.bool_ and
          np.isfinite(uniform).all(), "private assignment")
    if arm in BALANCED:
        check(int(used.sum()) == QUOTA*(tick//BLOCK), "already assigned")
    if arm == "phase":
        world = np.arange(WORLDS)[None, :]
        time = np.arange(tick,tick+BLOCK)[:, None]
        return (time+world+seed) % 4 == 0
    if arm in PREDICTED:
        check(scores is not None and scores.shape == (WORLDS,) and np.isfinite(scores).all(), "score")
        rank = scores if arm != "reverse" else -scores
    elif arm == "coins" and tick:
        # The first rank is the old uniform rank. Further draws have their own stream per update and boundary.
        rank = np.random.default_rng([277231, seed, update, tick]).random(WORLDS)
    else:
        rank = uniform
    order = np.argsort(-rank, kind="stable")
    if arm in BALANCED:
        order = order[~used[order]]
    mask = np.zeros(WORLDS, dtype=np.bool_)
    mask[order[:QUOTA]] = True
    return np.tile(mask,(BLOCK,1))


def inspect(mask, arm):
    import numpy as np
    check(arm in ARMS and mask.shape == (WINDOW,WORLDS) and mask.dtype == np.bool_ and
          (mask.sum(1) == QUOTA).all(), "per-action quantity")
    if arm != "phase":
        pieces = mask.reshape(WINDOW//BLOCK,BLOCK,WORLDS)
        check((pieces == pieces[:, :1, :]).all(), "changed within a block")
    else:
        check((mask.reshape(WINDOW//4,4,WORLDS).sum(1) == 1).all() and
              (mask[:-4] == mask[4:]).all(), "staggered schedule")
    totals = mask.sum(0)
    if arm in BALANCED or arm == "phase":
        check((totals == BLOCK).all(), "per-world budget")
    check((totals % BLOCK == 0).all(), "duration")
    return dict(exposure=np.bincount(totals//BLOCK,minlength=5).tolist(),
                changed=int((mask[1:] != mask[:-1]).sum()),
                mask=hashlib.sha256(mask.tobytes()).hexdigest())


def unpack(raw, arm, steps=20):
    import numpy as np
    check(len(raw)*8 == steps*WINDOW*WORLDS, "mask bytes")
    data = np.unpackbits(np.frombuffer(raw,dtype=np.uint8),bitorder="little")
    return [inspect(row, arm) for row in data.reshape(steps,WINDOW,WORLDS).astype(bool)]
