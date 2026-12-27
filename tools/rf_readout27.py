"""Native CPU interventions on the force clock. Preserve the original GPU and official judge."""
from __future__ import annotations

import ctypes as ct
from pathlib import Path
import subprocess
from unittest.mock import patch

from tools import rf_cpu_lane as lane, rf_history27 as h, rf_value26 as v, rf_exchange26 as old
from tools.rf_pool import check, read, sha
from tools.rf_reconcile26 import GPU

ROOT = Path(__file__).resolve().parents[1]
NATIVE = "8a27e37ea8bfb1d364848f3d299b423d2e822a2aa33edd92e4baa3600aa49f41"
ROUTE = "3b7f9a5b7571ae1a57a3caa7465225c572c93d6620762ed2a0474aa4b19b7574"
MODES = {"hi-mean": ("high", 1., True), "mid-last": ("low", .4, False),
         "mid-mean": ("low", .4, True), "low-mean": ("low", 1., True), "energy-mean": ("energy", 1., True)}
METHODS = ("last", "mean")
SUBS = (40, 20, 10, 5, 2)
PILOT = (2319017,2319018)


def design():
    q = {"compile": dict(kind="build")}
    for s in PILOT:
        q[f"test-{s}"] = dict(kind="test", seed=s, age=320, needs=["compile"])
    q["handoff"] = dict(kind="handoff", needs=[f"test-{s}" for s in PILOT],
                        hold=["../history27/lanes-complete.json#plan","==",NATIVE])
    for age in (448, 256, 64):
        for s in h.TEST:
            q[f"physical-{age}-{s}"] = dict(kind="physical", seed=s, age=age, needs=["handoff"])
    for order in h.ORDERS:
        for i,s in enumerate(h.TEST):
            keys = []
            for code in (list(MODES) if (order+i)%2 == 0 else list(MODES)[::-1]):
                arm, dt, mean = MODES[code]
                k = f"run-{s}-{order}-{code}"
                p = "exam-"+k[4:]
                q[k] = dict(kind="train", label=code, seed=s, age=h.PARENT, order=order,
                            arm=arm, dt=dt, mean=mean, updates=h.UPDATES, needs=["handoff"])
                q[p] = dict(kind="screen", seed=s, order=order, arm=arm, label=code, needs=[k])
                keys.append(p)
            q[f"control-{s}-{order}"] = dict(kind="control", seed=s, order=order, needs=keys)
    return {k: dict(j, cpu=True, python="py40") for k,j in q.items()}


def jobs(root):
    check(sha(root.parent/"history27/plan.json") == NATIVE and sha(root.parent/"route27/plan.json") == ROUTE,
          "source contracts")
    d = design()
    for b in (1,2):
        r = read(root.parent/f"long23/receipts/b{b}-tile02.json")
        check(r["plan"] == GPU and r["verified"], "source identity")
        for x in d.values():
            if "age" in x and str(x["seed"]) in r["models"]:
                x["parent"] = r["models"][str(x["seed"])]["ck"][str(x["age"])]
    check(all("parent" in j for j in d.values() if "age" in j), "all checkpoints")
    return d


def build(folder):
    import mujoco as mj
    check(mj.__version__ == "4.0.0", "native version")
    base = Path(mj.__file__).parent
    lib = next(base.glob("libmujoco.so.*"))
    src = ROOT/"robofidelity/readout27.c"
    out = folder/"readout.so"
    args = ["cc", "-O3", "-fPIC", "-shared", "-I"+str(base/"include"), str(src), "-o", str(out),
            "-L"+str(base), "-l:"+lib.name, "-Wl,-rpath,"+str(base)]
    subprocess.run(args, check=True)
    return dict(eligible=True, binary=sha(out), engine=sha(lib), source=sha(src), version=mj.__version__)


class Instrument:
    def __init__(self, p, shared):
        import numpy as np
        self.p = p
        self.lib = ct.CDLL(str(shared))
        self.mean, self.last = np.zeros_like(p.fz), np.zeros_like(p.fz)
        self.use_mean = False
        self.store = False
        self.readings = []

    def act(self, how, ctrl, down, live=None):
        import numpy as np
        t, p = lane.t, self.p
        m, sub, fast = how
        check(fast is None and sub in SUBS and ctrl.shape == (p.n,12) and down.shape == (p.n,), "native ABI")
        mask = np.ones(p.n, dtype=np.uint8) if live is None else np.ascontiguousarray(live, dtype=np.uint8)
        check(mask.shape == (p.n,), "worlds")
        c, w = np.ascontiguousarray(ctrl, np.float64), np.ascontiguousarray(down, np.float64)
        def ptr(y):
            check(y.flags.c_contiguous, "native layout")
            return ct.c_void_p(y.ctypes.data)
        rc = self.lib.rf_readout27(ct.c_void_p(m._address),p.at,ptr(mask),p.n,ptr(c),ptr(w),lane.TRUNK,
                                   ptr(lane.FEET),sub,ptr(p.xy),ptr(p.pos),ptr(self.last),ptr(p.q),ptr(p.v),
                                   ptr(p.count),ptr(self.mean))
        check(rc == 0, "native force failure "+str(rc))
        p.fz[:] = self.mean if self.use_mean else self.last
        if self.store:
            check(live is None, "store complete worlds only")
            self.readings.append((self.last.copy(), self.mean.copy()))
        return t.tensor(p.q, dtype=t.float32), t.tensor(p.v, dtype=t.float32)


def library(root):
    f = root/"runs/compile/readout.so"
    check(sha(f) == read(root/"receipts/compile.json")["binary"], "instrument identity")
    return f


def validate(root, j):
    """Exact comparison with the original native transition, plus a two-part active mask."""
    import numpy as np
    t, net, env, high, low = h.inputs(root,j)
    z = t.randn(32, 512, 12, generator=h.generator(t,j["seed"],j["age"],0))
    start = env.snapshot()
    before = lane.batch(env.rollout(net, z, high))
    end = env.snapshot()
    seen = env.p.fz.copy()
    env.restore(start)
    instrument = Instrument(env.p, library(root))
    with patch.object(env.p, "act", instrument.act):
        after = lane.batch(env.rollout(net,z,high))
    check(all(t.equal(before[k],after[k]) for k in before) and np.array_equal(seen,env.p.fz), "changed observation")
    assert_state = env.snapshot()
    check(all(t.equal(assert_state[k],end[k]) for k in end), "changed state")
    env.restore(start)
    pick = np.arange(512)%4 == 0
    def split(how,c,w):
        instrument.act(how,c,w,pick)
        return instrument.act(how,c,w,~pick)
    with patch.object(env.p,"act",split):
        dual = lane.batch(env.rollout(net,z,high))
    check(all(t.equal(before[k],dual[k]) for k in before) and not env.p.warnings(), "incomplete writes")
    return dict(eligible=True, actions=32, worlds=512, fields=sorted(before), state=old.fingerprint(end["phys"]))


def release(root):
    prev = root.parent/"history27"
    check(sha(prev/"plan.json") == NATIVE == read(prev/"lanes-complete.json")["plan"], "CPU handoff")
    z = read(root.parent/"route27/receipts/native.json")
    check(z["plan"] == ROUTE and z["eligible"] and z["readout"]["force_bits"] == 7680, "calibration")
    return dict(eligible=True, history=NATIVE, readout=ROUTE, retained_conditions=["high","low","energy"])


def physical(root, j):
    import numpy as np
    from p03.e11_signal import TH
    t, net, env, high, low = h.inputs(root, j)
    seed, age = j["seed"], j["age"]
    noise = h.generator(t,seed,age,0)
    for _ in range(6):
        env.rollout(net,t.randn(32,512,12,generator=noise),high,record=False)
    z = t.randn(32,512,12,generator=noise)
    check(not env.p.warnings(), "parent warning")
    state, initial, base = env.snapshot(), net.keep(), net.vector()
    instrument = Instrument(env.p,library(root))
    instrument.store = True
    permutations = [lane.orders(h.generator(t,seed,age,2+a),16384) for a in (0,1)]
    table, reference, activities = {}, {}, {}
    probe = None
    for sub in SUBS:
        pair = {}
        for idx,method in enumerate(METHODS):
            env.restore(state)
            env.p.count[:] = 0
            instrument.use_mean = method == "mean"
            instrument.readings = []
            with patch.object(env.p, "act", instrument.act):
                b = lane.batch(env.rollout(net,z,lane.physics(2./sub,engine=True)))
            check(not env.p.warnings() and int(env.p.count[1]) == 16384*10*sub, "native coverage")
            values = np.stack([r[idx] for r in instrument.readings])
            check(values.shape == (32,10,512,4) and np.isfinite(values).all(), "force shape")
            final = old.fingerprint(env.snapshot()["phys"])
            if probe is None:
                probe = b["x"][::4].clone()
            steps = [v.effects(net,initial,lane,b,perm,probe) for perm in permutations]
            if sub == 40:
                reference[method] = (b,values,steps)
            ref, truth, ideal = reference[method]
            diff = values-truth
            row = dict(actor=[v.delta(x,y,base) for x,y in zip(ideal,steps,strict=True)],
                       substeps=int(env.p.count[1]), force_MAE=float(np.abs(diff).mean()),
                       support=int(((values >= TH) != (truth >= TH)).sum()), lifted=int(((values < 1.) != (truth < 1.)).sum()),
                       flips=int((b["swap"] != ref["swap"]).sum()), terminals=int((b["term"] != ref["term"]).sum()),
                       value_mse=float((b["value"]-ref["value"]).double().square().mean()),
                       swaps=int(b["swap"].sum()), state=final)
            pair[method] = (b,steps)
            table[f"{sub}-{method}"] = row
        left, right = (pair[k][0] for k in METHODS)
        same = [k for k in lane.NAMES if k not in ("r","label","swap")]
        check(all(t.equal(left[k],right[k]) for k in same) and
              table[f"{sub}-last"]["state"] == table[f"{sub}-mean"]["state"], "history changed physics")
        activities[sub] = dict(swap_changes=int((left["swap"] != right["swap"]).sum()),
                               actor=[v.delta(x,y,base) for x,y in zip(pair["last"][1],pair["mean"][1],strict=True)])
        print(seed,age,sub,activities[sub]["swap_changes"],flush=True)
    return dict(eligible=True, parent=old.fingerprint(state["phys"]), table=table, intervention=activities,
                support_bits=32*10*512*4, scope="CPU original or interval-average load, reference matched at 0.05 ms.")


def train(root, folder, j):
    original_inputs, original_fit = h.inputs, h.trained
    def setup(root, j):
        t, net, env, hi, lo = original_inputs(root, j)
        meter = Instrument(env.p, library(root))
        meter.use_mean = j["mean"]
        env.p.act = meter.act
        return t, net, env, hi, lane.physics(j["dt"], engine=True)
    def fit(root, age):
        return original_fit(root.parent/"history27",age)
    with patch.object(h,"inputs",setup), patch.object(h,"trained",fit):
        result = h.train(root,folder,j)
    return dict(result, mean_force=j["mean"], low_dt_ms=j["dt"])


def control(root, j):
    old_root = root.parent/"history27"
    s, i = j["seed"],j["order"]
    check(sha(old_root/"plan.json") == NATIVE, "prior")
    rows = {}
    common = set()
    panels = [(old_root, f"panel-{s}-{i}-{a}", a) for a in ("high","low","energy")]
    panels.extend((root, n, read(root/f"receipts/{n}.json")["job"]["label"]) for n in j["needs"])
    for directory, k, name in panels:
        f = directory/f"receipts/{k}.json"
        if not f.is_file():
            check(directory == old_root, "missing new result")
            return dict(eligible=False, missing=k)
        a = read(f)
        tr = read(directory/f"receipts/{a['job']['needs'][0]}.json")
        check(a["id"] == k and a["plan"] == sha(directory/"plan.json") == tr["plan"] and a["eligible"] and
              tr["eligible"] and a["job"]["seed"] == tr["job"]["seed"] == s and a["weights"] == tr["weights"] and
              tr["job"]["order"] == i and tr["rows"][-1]["actor"] == a["actor"], "actors")
        common.add((tr["job"]["parent"],*tr["initial"].values(),tuple(
            (x["noise"],x["permutation"]) for x in tr["rows"])))
        z = a["score"]
        check(z["out_of"] == 60 and z["worlds"] == 72, "original cases")
        rows[name] = dict(strict=z["strict"], falls=z["fall"], limits=z["joint_limit"],
                          steps=sum(x["substeps"] for x in tr["rows"]), actor=a["actor"])
    check(len(common) == 1 and set(rows) == {"high","low","energy",*MODES}, "paired data")
    for key, other in (("high","hi-mean"), ("low","low-mean"), ("energy","energy-mean"),
                       ("mid-last","mid-mean")):
        check(rows[key]["steps"] == rows[other]["steps"], "metered work")
    return dict(eligible=True, results=rows)


def measure(root, folder, job):
    k = job["kind"]
    if k == "build":
        return build(folder)
    if k == "test":
        return validate(root,job)
    if k == "handoff":
        return release(root)
    if k == "physical":
        return physical(root,job)
    if k == "train":
        return train(root,folder,job)
    if k == "screen":
        return h.panel(root,job)
    check(k == "control", "task")
    return control(root,job)
