"""Separate combinatorial interaction, missing information, and actual policy quality for transfer27."""
from __future__ import annotations

from pathlib import Path
import argparse
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from robofidelity import transfer27 as selection
from tools import rf_transfer27 as trial, rf_review27 as review
from tools.rf_branches27 import archive
from tools.rf_pool import check, sha


def additive(subsets, values):
    """Orthogonal projection on the zero-sum linear span under the uniform fixed-k design."""
    import numpy as np
    z = np.asarray(subsets,dtype=float)
    n = z.shape[1]
    k = int(z[0].sum())
    m = len(z)
    p = k/n
    check(0 < k < n and values.shape == (m,) and np.isfinite(values).all() and
          ((z==0)|(z==1)).all() and (z.sum(1)==k).all(), "roster objective")
    centered = z-p
    gram = centered.T@centered/m
    population = n*p*(1-p)/(n-1)*(np.eye(n)-np.ones((n,n))/n)
    check(np.allclose(gram,population,atol=1e-12,rtol=1e-12) and
          np.allclose(z.mean(0),p,rtol=0,atol=1e-12),"balanced design")
    base = float(values.mean())
    gain = ((1-z).T@values)/(m*(1-p))-(z.T@values)/(m*p)
    fitted = base-(n-1)/n*(z@gain)
    error = values-fitted
    scale = max(abs(base),float(np.abs(values).max()),1e-12)
    check(abs(error.mean()) <= 1e-10*scale and np.abs(error@z).max() <= m*1e-10*scale,
          "nonorthogonal residual")
    return fitted, gain


def window(values, labels, costs):
    import numpy as np
    m = selection.subsets()
    fitted, gain = additive(m,values)
    avg = float(values.mean())
    check(avg > 0 and np.allclose(gain/max(avg/16,1.e-12),labels[:,1],rtol=1e-9,atol=1e-9),
          "recorded contrast")
    def pick(scores):
        selected = np.argsort(-scores,kind="stable")[:4]
        found, = np.flatnonzero(m[:,selected].sum(1) == 4)
        return int(found)
    oracle = int(values.argmin())
    choice = pick(labels[:,1])
    simple = pick(labels[:,0])
    fit_loss = float(values[choice]-values[oracle])
    bound = 2*float(np.abs(values-fitted).max())
    check(abs(fitted[choice]-fitted.min()) <= 1.e-10*avg and
          fit_loss <= bound+1.e-10*avg and abs(costs["random"]-avg) <= 1.e-10*avg and
          abs(costs["post"]-float(values.min())) <= 1.e-10*avg, "fixed cardinality bound")
    tss = float(np.square(values-avg).sum())
    residual = float(np.square(values-fitted).sum())
    return dict(best=float(values[oracle]/avg), actual_exchange=float(values[choice]/avg),
                actual_energy=float(values[simple]/avg), linear_gap=fit_loss/avg, bound=bound/avg,
                predicted_gap=(costs["exchange"]-float(values[choice]))/avg,
                explained=1-residual/tss if tss > 0 else None,
                optimal_match=int(choice==oracle), overlap=int(m[choice]@m[oracle]),
                **{k:costs[k]/avg for k in ("energy","exchange","reverse","mechanical")})


def composition(tables, candidate, ref="zero"):
    """Symmetric, descriptive decomposition of a change across development scenario panels."""
    stats = []
    for name in ("previous","additional"):
        z = tables[name]
        a,b = z[candidate],z[ref]
        bins = []
        for (n,success,_),(m,base,_) in zip(a["bins"],b["bins"],strict=True):
            check(n == m and n > 0, "matched bin")
            bins.append((n/a["cases"],(success-base)/n))
        check(sum(row[0] for row in a["bins"]) == a["cases"] == b["cases"], "panel size")
        stats.append(bins)
    mix = sum((v-w)*(a+b)/2 for (w,a),(v,b) in zip(*stats,strict=True))
    within = sum((w+v)*(b-a)/2 for (w,a),(v,b) in zip(*stats,strict=True))
    effects = [sum(w*a for w,a in z) for z in stats]
    check(abs(effects[1]-effects[0]-mix-within) < 1.e-12, "case-mix identity")
    return dict(previous_pp=100*effects[0], additional_pp=100*effects[1],
                mix_pp=100*mix, within_pp=100*within)


def analyze(directory):
    import numpy as np
    study = review.Batch(directory,"transfer27")
    source = study.receipt("report")
    check(source["eligible"] and set(study.states.values()) == {"done"}, "complete study required")
    out = {}
    for robot in trial.ROBOTS:
        out[robot] = {}
        for age in selection.AGES:
            rows = {}
            for seed in trial.prior.SEEDS:
                key = f"label-{robot}-{age}-{seed}"
                z = archive(study,key,"labels.npz",study.receipt(key)["sha256"])
                group = 1 if seed in trial.SPLIT[1] else 2
                side = study.receipt(f"fit-{robot}-{age}-{group}")
                check(seed not in side["parents"] and seed in side["job"]["test"], "training overlap")
                readings = []
                for i,b in enumerate(side["scored"][str(seed)]):
                    values = selection.evaluate(selection.subsets(),z["constant"][i],z["linear"][i],z["quad"][i])
                    readings.append(window(values,z["y"][i],b))
                check(len(readings) == 8 and all(r["explained"] is not None for r in readings), "window variance")
                rows[seed] = {k:float(np.mean([v[k] for v in readings])) for k in readings[0]}
                old = source["results"][robot]["relative_proxy"][str(age)][str(seed)]
                for field in old:
                    check(abs(old[field]-rows[seed]["best" if field=="post" else field]) < 1.e-10, "old score")
            def metric(k):
                return [[rows[s][k] for s in group] for group in trial.SPLIT.values()]
            means = {k:float(np.mean(metric(k))) for k in next(iter(rows.values()))}
            out[robot][age] = dict(by_id=rows, mean=means,
                       versus_mechanical=review.summary(metric("mechanical"),metric("exchange")),
                       loss_between_oracles=review.summary(metric("best"),metric("actual_exchange")),
                       prediction_minus_hindsight=review.summary(metric("actual_exchange"),metric("exchange")))
    shares = {}
    for robot, report in source["results"].items():
        tables = report["scores"]
        shares[robot] = {k:composition(tables,k) for k in tables["previous"] if k != "zero"}
    return dict(rows=out, panel_shift_vs_control=shares,
                signature=study.info(), source_receipt=sha(study.top/"receipts/report.json"),
                scope="All fixed-quota subsets on held-out development labels. Separate from PPO, control and time.")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    result=analyze(args.directory)
    with args.output.open("x",encoding="utf8",newline="\n") as f:
        json.dump(result,f,sort_keys=True,separators=(",",":"),allow_nan=False)
        f.write("\n")
