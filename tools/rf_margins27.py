"""Diagnose a budget decision separately from its ranking. CPU-only and no changes to deployed prices."""
from pathlib import Path
import argparse
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from robofidelity import budget27 as rule, exchange26
from tools import rf_history27 as hist, rf_review27 as review
from tools.rf_pool import sha, check


def arrays(batch, age, training):
    import numpy as np
    x, y, observations = [], [], []
    cohort = hist.TRAIN if training else hist.VALID
    for seed in cohort:
        key = f"{'sample' if training else 'hold'}-{age}-{seed}"
        q = batch.receipt(key)
        path = f"runs/{key}/labels.npz"
        check(q["labels"] == batch.files[path]["sha256"] == sha(batch.top/path) and
              q["job"]["age"] == age and q["job"]["seed"] == seed, "frozen labels")
        with np.load(batch.top/path, allow_pickle=False) as z:
            x.append(z["x"].astype(float))
            y.append(z["y"][:, :, 0])
        if not training:
            check(q["fit"] == batch.files[f"receipts/fit-{age}.json"]["sha256"], "frozen model")
            observations.extend([r["coverage"]["energy"]["energy"] for r in q["windows"]])
    x, y = np.concatenate(x), np.concatenate(y)
    check(x.shape == (hist.WINDOWS*len(cohort), 512, len(exchange26.FEATURES)) and y.shape == x.shape[:2]
          and np.isfinite(x).all() and np.isfinite(y).all() and y.min() >= 0 and (y.sum(1) > 0).all(),
          "label coverage")
    return x, y/y.sum(1, keepdims=True), observations


def scores(x, model):
    import numpy as np
    check(tuple(model["features"]) == exchange26.FEATURES and model["columns"] in (["energy"], ["energy","metric"]),
          "feature binding")
    z = ((x-model["mean"])/model["sd"]).clip(-5, 5)
    beta = np.asarray(model["beta"])[:, 0]
    raw = np.concatenate((z,z*z,z[:,:,:1]*z,z[:,:,10:11]*z,z[:,:,5:6]*z,z[:,:,34:35]*z), axis=2)@beta
    check(np.isfinite(raw).all(), "score")
    return raw


def projection(s):
    """Euclidean projection onto nonnegative vectors of mean one. Each row is a separate policy."""
    import numpy as np
    check(s.ndim == 2 and np.isfinite(s).all() and min(s.shape) > 0, "batch")
    n = s.shape[1]
    s = s-s.mean(1, keepdims=True)
    z = np.sort(s, axis=1)[:, ::-1]
    shift = (z.cumsum(1)-n)/np.arange(1, n+1)
    rho = (z > shift).sum(1)
    out = (s-shift[np.arange(len(s)),rho-1,None]).clip(0)
    check((rho > 0).all() and np.allclose(out.sum(1), n, rtol=1e-11, atol=1e-11), "simplex")
    return out


def curves(s, y):
    import numpy as np
    order = np.argsort(-s, kind="stable", axis=1)
    def value(w):
        z = np.take_along_axis(w, order, axis=1).cumsum(1)
        return z[:,np.array(rule.OPTIONS)-1]/z[:, -1:].clip(1e-12)
    zero = s-s.mean(1,keepdims=True)
    return {"observed": value(y), "original": value((s+1).clip(0)),
            "center": value((zero+1).clip(0)), "project": value(projection(s))}


def marginal_risk(g, h):
    """Integrated lost proxy gain under the two separate incremental prices from zero to one."""
    import numpy as np
    check(g.shape == h.shape and g.ndim == 2 and g.shape[1] == 3, "quota curves")
    for v in (g, h):
        check(np.isfinite(v).all() and v.min() >= 0 and v.max() <= 1+1e-12 and
              (np.diff(v, axis=1) >= -1e-12).all(), "mass order")
    return .5*np.square(np.diff(g-h, axis=1))


def refit(x, target):
    """Energy column of the registered ridge fit, evaluated on the other eight identities."""
    import numpy as np
    n, w, f = x.shape
    x = x.reshape(-1, f)
    m, sd = x.mean(0), x.std(0, ddof=1).clip(1e-6)
    z = ((x-m)/sd).clip(-5, 5)
    z = np.concatenate((z, z*z, z[:, :1]*z, z[:, 10:11]*z, z[:, 5:6]*z, z[:, 34:35]*z), axis=1)
    z = z.reshape(n, w, -1)
    z = (z-z.mean(1, keepdims=True)).reshape(n*w, -1)
    y = ((target-target.mean(1, keepdims=True))*w).reshape(-1)
    beta = np.linalg.solve(z.T@z/len(z)+.03*np.eye(z.shape[1]), z.T@y/len(z))
    return dict(features=list(exchange26.FEATURES), columns=["energy"],
                mean=m, sd=sd, beta=beta[:, None])


def calibration(x, y):
    """Two folds of eight complete training identities. No evaluation identities in the scalar fit."""
    import numpy as np
    check(len(x) == len(y) == 16*hist.WINDOWS, "calibration rows")
    first, second = np.split(np.arange(len(x)), 2)
    pred = np.empty(y.shape)
    for train, test in ((first, second), (second, first)):
        pred[test] = scores(x[test], refit(x[train], y[train]))
    estimates = curves(pred, y)
    uniform = np.array(rule.OPTIONS)/512
    target = estimates["observed"]
    error = np.diff(target-uniform, axis=1)
    signals = np.diff(estimates["project"]-uniform, axis=1)
    denom = float((signals*signals).sum())
    weight = float(np.clip((signals*error).sum()/denom, 0., 1.)) if denom else 0.
    return dict(weight=weight, frozen_curve=target.mean(0).tolist())


def rules(s, y, fit):
    import numpy as np
    d = curves(s, y)
    target = d.pop("observed")
    d["uniform"] = np.broadcast_to(np.array(rule.OPTIONS)/512, target.shape)
    d["constant"] = np.broadcast_to(fit["frozen_curve"], target.shape)
    d["shrink"] = fit["weight"]*d["project"]+(1-fit["weight"])*d["uniform"]
    return target, d


def measures(s, truth, variants, repeats=1):
    """Average windows first. Report the same eight parent policies throughout."""
    import numpy as np
    n = len(hist.VALID)
    check(len(s) % n == 0 and len(truth) == len(s), "parent windows")
    count = len(s)//n
    check(repeats > 0 and count % repeats == 0, "repetitions")
    def by_window(values, i):
        return values.reshape(n, count//repeats, repeats, -1)[:,i].mean((0,1)).tolist()
    def stats(v):
        return v.reshape(n, count, -1).mean(1)
    risks = {k: marginal_risk(v, truth) for k, v in variants.items()}
    loss = {k: stats(r).mean(1) for k, r in risks.items()}
    def details(name):
        v = variants[name]
        return dict(predicted=v.mean(0).tolist(), mae=np.abs(v-truth).mean(0).tolist(),
                    marginal_loss=risks[name].mean(0).tolist(), per_parent=loss[name].tolist(),
                    paired_vs_original=review.summary([loss["original"]], [loss[name]]))
    return dict(quota=list(rule.OPTIONS), observed=truth.mean(0).tolist(),
                shrink_vs_simple={k:review.summary([loss[k]],[loss['shrink']]) for k in ('constant','uniform')},
                ranks_per_parent=count, methods={k:details(k) for k in variants},
                score_mean_range=[float(s.mean(1).min()), float(s.mean(1).max())],
                zero_mass=int(((s+1).clip(0).sum(1) == 0).sum()), clipped_scores=int((s < -1).sum()),
                windows=[dict(observed=by_window(truth,i),
                              **{k: by_window(values,i) for k,values in variants.items()})
                         for i in range(count//repeats)])


def new_futures(history, future, age, x, pred):
    """No new features. Each of eight suffixes gets its own per-window normalization."""
    import numpy as np
    from tools import rf_horizon27 as protocol
    samples, chosen = [], []
    seen = set()
    for i, seed in enumerate(hist.VALID):
        key = f"probe-{age}-{seed}"
        r = future.receipt(key)
        old = history.receipt(f"hold-{age}-{seed}")
        check(r["job"]["receipt"] == history.files[f"receipts/hold-{age}-{seed}.json"]["sha256"] and
              r["job"]["fit"] == old["fit"] and r["columns"] == list(protocol.CONTROLS), "same inputs")
        path = f"runs/{key}/branches.npz"
        check(r["branches"] == sha(future.top/path) == future.files[path]["sha256"], "future label")
        with np.load(future.top/path, allow_pickle=False) as labels:
            for u in protocol.WINDOWS:
                j = i*hist.WINDOWS+u-1
                group = r["results"][str(u)]
                causal = labels[f"causal_{u}"][r["columns"].index("energy")]
                check(group["initial"] == old["windows"][u-1]["initial"] and
                      group["stopped"] == int((x[j, :, 0] == 0).sum()) and
                      np.allclose(causal, pred[j], rtol=1e-11, atol=1e-11) and
                      np.array_equal(np.argsort(-causal,kind="stable"),np.argsort(-pred[j],kind="stable")),
                      "changed history or rank")
                values = labels[f"energy_{u}"][:, -1].astype(float)
                check(values.shape == (protocol.REPS,512) and np.isfinite(values).all() and
                      (values >= 0).all() and (values.sum(1) > 0).all(), "suffix energy")
                for z in group["history"]:
                    check(z["suffix"] not in seen, "duplicate suffix")
                    seen.add(z["suffix"])
                samples.extend(values/values.sum(1, keepdims=True))
                chosen.extend([causal]*protocol.REPS)
    check(len(seen) == len(samples) == len(hist.VALID)*len(protocol.WINDOWS)*protocol.REPS, "suffixes")
    return np.stack(chosen), np.stack(samples)


def demand(costs, price, values, truth):
    import numpy as np
    rows = np.arange(len(values))
    choice = np.array([rule.maximize(v, costs, price) for v in values])
    utility = truth[rows, choice]-truth[:,1]
    fees = np.array(costs)[choice]-costs[1]
    return dict(counts=np.bincount(choice, minlength=3).tolist(), price=price,
                mean_quota=float(np.mean(np.array(rule.OPTIONS)[choice])),
                gain_delta=float(utility.mean()), table_delta_s=float(fees.mean()),
                within_mean_table_budget=bool(fees.mean() <= 1e-12),
                per_parent_gain=utility.reshape(len(hist.VALID),-1).mean(1).tolist())


def charged(device, age, train, hold, truth):
    """Only the pre-existing device prices transfer. This does not estimate mixed-batch seconds."""
    import statistics
    import numpy as np
    from tools.rf_budget27 import SAMPLES
    rec = device.receipt(f"price-{age}")
    check(rec["parents"] == list(hist.TRAIN) and rec["states"] == 96 and
          rec["options"] == list(rule.OPTIONS) and
          [z["window"] for z in rec["rows"]] == list(SAMPLES), "pricing sample")
    c = rec["costs"]
    for k, fee in zip(rule.OPTIONS,c,strict=True):
        seen = []
        for z in rec["rows"]:
            pair = [e for e in z["measurements"] if e["k"] == k]
            check(len(pair) == 2 and pair[0]["sha256"] == pair[1]["sha256"], "cost repeats")
            seen.extend(e["rollout_s"] for e in pair)
        check(statistics.median(seen) == fee, "fee")
    values = [v for row in rec["rows"] for v in row["gains"]]
    check(rule.fit_price(values,c) == rec["decision"], "device price")
    original = rec["decision"]["price"]
    study = {}
    for k in hold:
        at = np.array([i*hist.WINDOWS+u for u in SAMPLES for i in range(len(hist.TRAIN))])
        refit_price = rule.fit_price(train[k][at].tolist(),c)["price"]
        study[k] = dict(pinned=demand(c, original, hold[k], truth),
                        from_training=demand(c, refit_price, hold[k], truth))
    return dict(costs=c, device=rec["decision"], scenarios=study,
                fixed128=float(truth[:,1].mean()), ranks=len(truth))


def audit(base, mode):
    import numpy as np
    history = review.Batch(base,"history27")
    extra = None
    if mode in ("priced", "future"):
        extra = review.Batch(base, {"priced":"budget27","future":"horizon27"}[mode])
    data = {}
    for age in rule.AGES:
        q = history.receipt(f"fit-{age}")
        check(q["parents"] == list(hist.TRAIN) and set(hist.TRAIN).isdisjoint(hist.VALID), "split")
        x, y, _ = arrays(history, age, True)
        test, z, observed = arrays(history, age, False)
        check(np.allclose(refit(x,y)["beta"][:,0], np.asarray(q["model"]["beta"])[:,0], atol=1e-10, rtol=1e-11),
              "energy column")
        cal = calibration(x,y)
        predicted = scores(test,q["model"])
        truth, variants = rules(predicted,z,cal)
        check(np.allclose(truth[:,1], observed, atol=1e-12, rtol=0), "native rank coverage")
        study = dict(calibration=cal)
        if mode == "priced":
            train = rules(scores(x,q["model"]),y,cal)[1]
            study["prices"] = charged(extra,age,train,variants,truth)
        elif mode == "future":
            s, target = new_futures(history,extra,age,test,predicted)
            from tools import rf_horizon27 as protocol
            study["fresh"] = measures(s,*rules(s,target,cal),repeats=protocol.REPS)
            idx = [i*hist.WINDOWS+u-1 for i in range(len(hist.VALID)) for u in protocol.WINDOWS]
            study["old"] = measures(predicted[idx],*rules(predicted[idx],z[idx],cal))
        else:
            check(mode == "native", "study")
            study["native"] = measures(predicted,truth,variants)
        data[age] = study
    return dict(ages=data, mode=mode, training=list(hist.TRAIN), validation=list(hist.VALID),
                inputs=[v.info() for v in (history,extra) if v is not None],
                scope="Same ranking, held-out native labels. Exploratory gap and allocation only. No policy or delivery credit.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("native","future","priced"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = audit(args.directory, args.mode)
    with args.output.open("x", encoding="utf8", newline="\n") as f:
        json.dump(result, f, sort_keys=True, separators=(",", ":"), allow_nan=False)
        f.write("\n")
