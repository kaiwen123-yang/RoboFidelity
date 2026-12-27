"""D54 native Go2. Timing and depth of protection, with independent actors and a fixed fine-action budget."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import statistics
import sys
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from robofidelity import cadence27 as timing, history27 as learner, exchange26 as ex
from tools import rf_history27 as old, rf_cpu_lane as lane, rf_exchange26 as exchange
from tools import rf_review27 as review, rf_nativeproof27 as proof
from tools.rf_outcome27 import cpu_comparison
from tools.rf_pool import check, read, write, sha

HISTORY = "8a27e37ea8bfb1d364848f3d299b423d2e822a2aa33edd92e4baa3600aa49f41"
GRIP = "c27ba25ebe037784891326288f1a53a74089cd7e9461bbf0767fde7db5caf9bd"
REFERENCE = ("energy", "random", "periodic")
AGE = 448
ALL = (*REFERENCE, *timing.ARMS)
CONTRASTS = (("priority","rotate"), ("priority","reverse"), ("priority","periodic"),
             ("priority","energy"), ("priority","phase"), ("priority","free"),
             ("free","coins"), ("free","energy"), ("coins","random"),
             ("rotate","coins"), ("phase","periodic"), ("rotate","phase"))


def inputs(root):
    history = review.Batch(root.parent, "history27")
    check(history.h == HISTORY and set(history.states.values()) == {"done"} and
          sha(root.parent/"grip27/plan.json") == GRIP, "CPU handoff")
    fit = history.receipt(f"fit-{AGE}")
    check(fit["parents"] == list(old.TRAIN) and set(old.TRAIN).isdisjoint(old.TEST), "energy fit")
    parents = {}
    for s in old.TEST:
        ref = history.receipt(f"train-{s}-0-energy")
        ck = sha(old.checkpoint(root,s,AGE))
        check(ref["job"]["parent"] == ck and ref["job"]["age"] == AGE, "parent")
        parents[str(s)] = ck
    return dict(parents=parents, model=history.files[f"receipts/fit-{AGE}.json"]["sha256"],
                manifest=history.ledger["members"])


def design(binding):
    jobs = dict(source=dict(kind="source", binding=binding),
                release=dict(kind="release", needs=["source"],
                             hold=["../grip27/lanes-complete.json#plan","==",GRIP]),
                guard=dict(kind="guard", needs=["release"], seed=old.TEST[0], age=AGE,
                           parent=binding["parents"][str(old.TEST[0])], model=binding["model"]))
    for order in old.ORDERS:
        for index, s in enumerate(old.TEST):
            group = []
            shift = index % len(timing.ARMS)
            rotation = timing.ARMS[shift:]+timing.ARMS[:shift]
            for arm in (rotation if order == 0 else rotation[::-1]):
                k = f"{s}-{order}-{arm}"
                jobs["train-"+k] = dict(kind="train", needs=["guard"], seed=s, age=AGE, order=order,
                    updates=old.UPDATES, arm=arm, parent=binding["parents"][str(s)], model=binding["model"])
                jobs["panel-"+k] = dict(kind="panel", needs=["train-"+k], seed=s, order=order, arm=arm)
                group.append("panel-"+k)
            jobs[f"pair-{s}-{order}"] = dict(kind="pair", needs=group, seed=s, order=order,
                                            manifest=binding["manifest"])
    jobs["report"] = dict(kind="report", after=list(jobs))
    return {k:dict(j,cpu=True,python="py40") for k,j in jobs.items()}


def jobs(root):
    return design(inputs(root))


def advance(t, net, env, noise, uniform, hi, lo, arm, selector, age, *, seed, update, audit,
            fixed=None):
    """Recompute scores from the live state every eight actions; form GAE once for all 32."""
    import numpy as np
    check(arm in timing.ARMS and noise.shape == (32,512,12) and uniform.shape == (512,)
          and age == AGE and hi[1] == 10 and lo[1] == 2, "native protocol")
    p = env.p
    act = p.act
    p.count[:] = 0
    used = np.zeros(512,dtype=np.bool_)
    selected = []
    rows = []
    elapsed = 0.
    start = time.perf_counter()
    for offset in range(0,32,8):
        tick = time.perf_counter()
        scores = None
        if fixed is not None:
            # Split an existing 32-action roster into four parts without changing any request.
            mask = np.tile(fixed, (8,1))
        else:
            if arm in timing.PREDICTED:
                now = learner.first_action(net,env,lane,noise[offset],age)
                scores = selector(now).detach().numpy()
            mask = timing.select(arm,offset,seed,update,used,uniform.numpy(),scores)
        used |= mask[0]
        elapsed += time.perf_counter()-tick
        def active(_, ctrl, down):
            current = mask[len(selected)-offset]
            selected.append(current)
            act(hi,ctrl,down,current)
            return act(lo,ctrl,down,~current)
        with patch.object(p,"act",active):
            rows.extend(env.rollout(net,noise[offset:offset+8],hi))
        check(len(rows) == len(selected) == offset+8, "action alignment")
    batch = lane.batch(rows)
    rollout = time.perf_counter()-start
    check(not p.warnings() and int(p.count[1]) == 655360, "actual steps")
    schedule = np.stack(selected)
    meta = timing.inspect(schedule, arm)
    audit.extend(np.packbits(schedule, bitorder="little").tobytes())
    return batch, dict(**meta, high=int(schedule.sum()), substeps=int(p.count[1]), newton=int(p.count[0]),
                       rollout_s=rollout, selection_s=elapsed)


def predictor(root, job):
    model, ref = old.trained(root.parent/"history27", AGE)
    check(ref == job["model"], "frozen score")
    return lambda x: ex.predict(x, model)[:,0], ref


def guard(root, job):
    """Motion, GAE, actor and first optimizer step group of the original energy run must still match."""
    seed = job["seed"]
    t, net, env, hi, lo = old.inputs(root,job)
    select, ref = predictor(root,job)
    noise = t.randn(32,512,12,generator=old.generator(t,seed,AGE,0))
    uniform = t.rand(512,generator=old.generator(t,seed,AGE,1))
    state = env.snapshot()
    rank = select(learner.first_action(net,env,lane,noise[0],AGE))
    fixed = ex.score_mask(rank[None])[0].numpy()
    prior, original = old.advance(t,net,env,noise,uniform,hi,lo,"energy",select,AGE)
    expected = env.snapshot()
    env.restore(state)
    record = bytearray()
    data, costs = advance(t,net,env,noise,uniform,hi,lo,"free",select,AGE,
                          seed=seed,update=0,audit=record,fixed=fixed)
    actual = env.snapshot()
    check(prior.keys() == data.keys() and all(t.equal(v,data[k]) for k,v in prior.items())
          and expected.keys() == actual.keys() and all(t.equal(v,actual[k]) for k,v in expected.items()),
          "chunked sampling or GAE changed")
    check(all(costs[k] == original[k] for k in ("mask","high","substeps","newton")) and
          timing.unpack(bytes(record),"free",1)[0]["exposure"] == [384,0,0,0,128], "frozen mask")
    order = lane.orders(old.generator(t,seed,AGE,2),16384)
    lane.update(net,data,order,512)
    earlier = review.Batch(root.parent,"history27").receipt(f"train-{seed}-0-energy")
    row = earlier["rows"][0]
    check(row["actor"] == exchange.fingerprint(net.vector()) and row["mask"] == costs["mask"] and
          row["noise"] == exchange.fingerprint(noise) and
          row["permutation"] == exchange.fingerprint(t.stack(order)) and earlier["model"] == ref, "actor")
    return dict(eligible=True,actor=row["actor"],mask=row["mask"],fields=sorted(prior),state=sorted(actual),
                optimizer_steps=32)


def train(root, folder, job):
    seed = job["seed"]
    check(job["arm"] in timing.ARMS and seed in old.TEST, "development method")
    saved = bytearray()
    def choose(_, j):
        return predictor(root, j) if j["arm"] in timing.PREDICTED else (None,None)
    def collect(*args):
        return advance(*args,seed=seed,update=len(saved)//2048,audit=saved)
    with patch.object(old,"rank",choose), patch.object(old,"advance",collect):
        result = old.train(root,folder,job)
    dest = folder/"requests.bin"
    with dest.open("xb") as out:
        out.write(saved)
    audit_trace(saved,job["arm"],result["rows"])
    return dict(result, requests=sha(dest))


def audit_trace(raw, arm, rows):
    check(len(rows) == old.UPDATES, "updates")
    for r, saved in zip(rows,timing.unpack(raw,arm,old.UPDATES),strict=True):
        check(all(r[k] == v for k,v in saved.items()) and r["high"] == 4096 and r["substeps"] == 655360,
              "private quotas")


def pair(root, job):
    import numpy as np
    seed, order = job["seed"], job["order"]
    prefix = f"{seed}-{order}-"
    history = review.Batch(root.parent, "history27")
    manifest = history.top/"upload/members.json"
    check(history.h == HISTORY and sha(manifest) == job["manifest"], "published control arms")
    h = sha(root/"plan.json")
    def local(key):
        row = read(root/f"receipts/{key}.json")
        check(row["id"] == key and row["eligible"] and row["plan"] == h, "local signature")
        return row
    common, results, first = set(), {}, {}
    check(set(job["needs"]) == {"panel-"+prefix+a for a in timing.ARMS}, "new controls")
    for arm in ALL:
        key = prefix+arm
        fetch = history.receipt if arm in REFERENCE else local
        x, y = fetch("train-"+key), fetch("panel-"+key)
        data = x["rows"]
        check(x["job"]["seed"] == y["job"]["seed"] == seed and x["job"]["order"] == y["job"]["order"] == order
              and x["job"]["arm"] == y["job"]["arm"] == arm and x["weights"] == y["weights"] and
              y["actor"] == data[-1]["actor"] and y["job"]["needs"] == ["train-"+key], "actor pairing")
        common.add((x["job"]["parent"], x["initial"]["state"], x["initial"]["actor"], x["initial"]["schedule"],
                    tuple((p["noise"],p["permutation"]) for p in data)))
        check(len(data) == old.UPDATES and all(r["step"] == i and r["high"] == 4096 and r["substeps"] == 655360
              for i,r in enumerate(data,1)), "budget")
        record = dict(actor=y["actor"], selected_s=sum(v["selection_s"] for v in data),
                      rollout_s=sum(v["rollout_s"] for v in data))
        if arm not in REFERENCE:
            folder = root/"runs"/("train-"+key)
            choices = folder/"requests.bin"
            check(sha(choices) == x["requests"] and sha(folder/"actor.pt") == y["weights"], "new evidence")
            blob = choices.read_bytes()
            audit_trace(blob,arm,data)
            first[arm] = np.unpackbits(np.frombuffer(blob,dtype=np.uint8),bitorder="little").reshape(
                old.UPDATES,32,512)[:,0].astype(bool)
            record.update(exposure=np.sum([p["exposure"] for p in data],0).tolist(),
                          changes=sum(p["changed"] for p in data))
        else:
            first[arm] = [p["mask"] for p in data]
        score = y["score"]
        proof.decode(score)
        results[arm] = dict(**record,strict=score["strict"],falls=score["fall"],limits=score["joint_limit"],
                            passes=score["mask"], panels=score["panels"])
    check(len(common) == 1, "input changed")
    # First block of the first update is common to old energy. Uniform ranks match in all updates.
    for arm, original, steps in (("priority","energy",1), ("free","energy",1),
                                 ("coins","random",20), ("rotate","random",20)):
        for i in range(steps):
            replay = np.tile(first[arm][i],(32,1))
            check(timing.inspect(replay,"free")["mask"] == first[original][i], "unpaired first block")
    return dict(eligible=True, methods=results, seed=seed, order=order)


def summarize(records):
    import numpy as np
    check(set(records) == {(s,i) for s in old.TEST for i in old.ORDERS} and
          all(set(v) == set(ALL) for v in records.values()), "paired panel coverage")
    contrasts = {}
    for arm, reference in CONTRASTS:
        chosen = {k: {a:v[a] for a in (arm,reference)} for k,v in records.items()}
        contrast = cpu_comparison(chosen,[old.TEST],reference,"strict","falls",60,72)[arm]
        by_id = {}
        wins = lost = 0
        for s in old.TEST:
            rows = []
            for i in old.ORDERS:
                a,b = (records[s,i][name] for name in (arm,reference))
                def mask(x):
                    return np.unpackbits(np.frombuffer(bytes.fromhex(x["passes"]),dtype=np.uint8))[:60].astype(int)
                gap = mask(a)-mask(b)
                check(int(gap.sum()) == a["strict"]-b["strict"], "joint cases")
                lost += int((gap < 0).sum())
                wins += int((gap > 0).sum())
                rows.append([int(gap.sum()),a["falls"]-b["falls"]])
            by_id[str(s)] = rows
        contrasts[arm+"-vs-"+reference] = dict(**contrast, by_id=by_id, gained=wins, lost=lost)
    arms = {}
    for name in ALL:
        samples = [v[name] for v in records.values()]
        total = {k:sum(x[k] for x in samples) for k in ("strict","falls","limits")}
        total.update(median_selection_s=statistics.median(x["selected_s"] for x in samples),
                     median_rollout_s=statistics.median(x["rollout_s"] for x in samples))
        if name in timing.ARMS:
            total.update(exposure=np.sum([x["exposure"] for x in samples],axis=0).tolist(),
                         changes=sum(x["changes"] for x in samples))
        arms[name] = total
    return dict(arms=arms,contrasts=contrasts,parents=list(old.TEST),orders=list(old.ORDERS),
                scope="20 updates, two permutations per development parent. 60/72 native cases. No GPU credit.")


def report(root, job):
    h = sha(root/"plan.json")
    states = {k:read(root/f"state/{k}.json")["state"] for k in job["after"]}
    records = {}
    for key, state in states.items():
        if state != "done" or not key.startswith("pair-"):
            continue
        r = read(root/f"receipts/{key}.json")
        check(r["id"] == key == f"pair-{r['seed']}-{r['order']}" and r["plan"] == h and r["eligible"],"pair")
        records[r["seed"],r["order"]] = r["methods"]
    complete = len(records) == len(old.TEST)*len(old.ORDERS) and set(states.values()) == {"done"}
    return dict(eligible=complete, counts=dict(Counter(states.values())),
                missing=[k for k,s in states.items() if s != "done"],
                comparison=summarize(records) if complete else None)


def measure(root, folder, job):
    kind = job["kind"]
    if kind == "source":
        x = inputs(root)
        matrix = Path("data/restart_cross/evaluation-repair.json")
        digest = sha(ROOT/matrix)
        check(digest == sha(root.parent/"history27/repo"/matrix) ==
              read(root.parent/"history27/plan.json")["pins"][matrix.as_posix()], "original panel file")
        return dict(eligible=x == job["binding"], binding=x, panel_matrix=digest)
    if kind == "release":
        return dict(eligible=read(root.parent/"grip27/lanes-complete.json")["plan"] == GRIP, predecessor=GRIP)
    if kind == "guard":
        return guard(root,job)
    if kind == "train":
        return train(root,folder,job)
    if kind == "panel":
        return old.panel(root,job)
    if kind == "pair":
        return pair(root,job)
    check(kind == "report", "job kind")
    result = report(root,job)
    write(folder/"comparison.json",result)
    return result
