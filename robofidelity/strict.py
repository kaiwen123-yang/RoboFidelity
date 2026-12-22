"""The 1,152 frozen E12 commands and the strict rule, for screens that run on another physics step or engine.

Panels, metrics and exchange count come from the frozen p03 and p04 modules. A screen says which checkpoints are worth the
frozen judge. It never says that a policy is qualified.
"""
from pathlib import Path
from unittest.mock import patch

import numpy as np

PANELS = ("now", "lag30", "straight")
KEYS = ("request", "omega", "cue", "bias", "down_N", "phases", "vy0", "stop", "restart")
NEED, NEED_EACH, FALLS = 816, 256, 11


# One tuple is one command per panel, case and side. The first is the panel of tools/rf_quality_behavior.py.
OFFSETS = ((3, 11, 27), (19, 23, 7), (13, 29, 1), (30, 5, 17))


def commands(full=True, sets=1):
    """All 1,152 commands, or 36 for each set."""
    from p03 import cmd_eval
    from p04.e12_eval import schedule
    with patch.object(cmd_eval, "PLAN", Path(__file__).resolve().parents[1]/"data/restart_cross"):
        panels = {p: schedule(p) for p in PANELS}
    if full:
        ids = [(p, i) for p in panels for i in range(384)]
    else:
        ids = [(p, j*64+32*side+off) for row in OFFSETS[:sets] for p, off in zip(PANELS, row) for j in range(6) for side in (0, 1)]
    rows = [{k: (panels[p][k][:, i] if panels[p][k].ndim == 2 else panels[p][k][i]) for k in KEYS} for p, i in ids]
    return ids, {k: np.stack([r[k] for r in rows], axis=-1) for k in KEYS}


def score(ids, x, xy, pos, fz, first, why, start):
    """xy, pos, fz are 2 ms base velocity, base position and foot load of shape (6000, commands, k); first is the action of the
    first failure or 600, why its bits (1 fall, 2 joint limit), start the initial base position."""
    from p03.e11_signal import panel_metrics
    from p04.e12_score import exchanges
    n = len(ids)
    x = dict(x, pose=pos[9::10], vel=xy[9::10], first=first, reason=why, warning=np.zeros((600, n), int))
    stops = np.flatnonzero(x["stop"] >= 0)
    whole = first[stops] == 600
    _, m = panel_metrics(x, stops, whole, xy)
    heading = np.cumsum(.02*x["omega"], 0)
    flags = np.zeros((len(stops), 7), bool)
    for k, i in enumerate(stops):
        good, visits = False, -1
        if whole[k]:
            hd = np.repeat(heading[:, i], 10)
            step = np.diff(pos[:, i].astype(float), axis=0, prepend=start[i][None])
            along = (step*np.stack([np.cos(hd), np.sin(hd)], 1)).sum(1)
            s, r = int(x["stop"][i]), int(x["restart"][i])
            good = all(along[10*h:10*h+500].sum() >= .01*x["request"][h:h+50, i].sum() for h in (s-50, r))
            visits = int(exchanges(fz[10*r:10*r+500, i].astype(float))[0])
        flags[k] = [whole[k], *[bool(m[key][k]) for key in ("before", "dense_settled", "speed", "progress")], good, visits > 0]
    strict = flags.all(1)
    names = [ids[i][0] for i in stops]
    panels = {p: int(sum(s for s, q in zip(strict, names) if q == p)) for p in PANELS}
    fall, limit = int(((why & 1) > 0).sum()), int(((why & 2) > 0).sum())
    total = int(strict.sum())
    ok = bool(n == 1152 and total >= NEED and min(panels.values()) >= NEED_EACH and fall <= FALLS and limit == 0)
    return dict(strict=total, out_of=len(stops), panels=panels, fall=fall, worlds=n, joint_limit=limit, passes_rule=ok,
                first=first.tolist(), reason=why.tolist(), mask=np.packbits(strict).tobytes().hex(),
                flags=np.packbits(flags, axis=0).tobytes().hex())
