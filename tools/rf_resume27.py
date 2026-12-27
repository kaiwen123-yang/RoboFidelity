"""Fill the missing relay26 contrasts from the original signed records on D54.

No job writes to the old batch. A replay of a comparison reads traces, not a new training.
"""
from __future__ import annotations

from pathlib import Path
import shutil

from tools import rf_relay26 as relay
from tools.rf_pool import check, read, sha

OLD = "d01fa2e854179747a9b9e9a2a47d09e9da628eab87e05d290e6f4d1cda319f3a"
MEMBERS = "445891c4ceffa47f859968deb53f267359898b2748eee061fae83e6400a88421"
BUNDLE = "49feb89047de4864710c0e012576fe978f7a2a50b4a98569112f658b8cbb06dc"
HANDOFF = "e5158921af9ac99d19de7ecb422dd802c3545321c72513616293834af4cb84be"
REUSE = ("compile", "fit-10", "fit-4", "route-10", "route-4")
RECHECK = ("equivalence-mj02", "equivalence-exchange", "equivalence-noA",
           "equivalence-exchange04", "compare-periodic", "compare-random")
MISSING = ("mj02", "mj04", "mj10", "energy", "exchange", "noA", "noC", "exchange04")


def scope(original, states):
    """Preserve the old order and use the original task definitions for all missing work."""
    expected = {key: "done" for key in original}
    expected.update(dict.fromkeys(RECHECK, "failed"))
    for name in MISSING:
        expected["d1-"+name] = expected["judge-"+name] = "blocked"
        if name in relay.REPEAT:
            expected["d2-"+name] = expected["compare-"+name] = "blocked"
    expected["compare-layout"] = "blocked"
    check(len(original) == 74 and set(expected) == set(original) and states == expected,
          "upstream scope changed")
    tasks = {}
    for key in (*REUSE, *RECHECK):
        tasks[key] = dict(kind="reuse" if key in REUSE else "recheck", cpu=True, previous=key,
                          original=OLD, members=MEMBERS, asset=947630865)
    for key, job in original.items():
        if states[key] == "blocked":
            check(set(job.get("needs", ())) <= tasks.keys(), "missing dependency")
            tasks[key] = job
    check(len(tasks) == 40, "repair scope")
    return tasks


def verified(root):
    p = root.parent/"relay26"
    v = read(p/"upload/verified.json")
    check(sha(p/"plan.json") == v["plan"] == OLD and v["id"] == 947630865 and v["sha256"] == BUNDLE
          and v["members"] == MEMBERS == sha(p/"upload/members.json"), "old published identity")
    return p, read(p/"upload/members.json")


def original_file(p, index, path):
    f = p/path
    check(f.resolve() == f and f.is_file() and index[path] == dict(bytes=f.stat().st_size, sha256=sha(f)),
          "changed released input "+path)
    return f


def jobs(root):
    p, index = verified(root)
    check(sha(root.parent/"handshare26/plan.json") == HANDOFF, "device handoff")
    original = read(original_file(p, index, "plan.json"))
    end = read(original_file(p, index, "lanes-complete.json"))
    spec = relay.jobs(root)
    check(end["plan"] == OLD and original["jobs"] == spec, "input including parents changed")
    # Only the receipt format, status and shipping tools changed. All numerical sources are pinned.
    for name, digest in original["pins"].items():
        if name not in {"tools/rf_relay26.py", "tools/rf_batch26.py", "tools/rf_ship26.py", "tools/rf_status26.py"}:
            check(sha(Path(__file__).resolve().parents[1]/name) == digest, "numerical source drift "+name)
    check(read(root.parent/"handshare26/lanes-complete.json")["plan"] == HANDOFF, "unverified handoff")
    return scope(spec, end["states"])


def recover(root, folder, job):
    old, idx = verified(root)
    key = job["previous"]
    used = {}

    def load(name):
        path = original_file(old, idx, name)
        used[name] = idx[name]["sha256"]
        return read(path)

    def receipt(k):
        rec = load(f"receipts/{k}.json")
        check(rec["plan"] == OLD and rec["id"] == k and rec["eligible"] and
              rec["job"] == read(old/"plan.json")["jobs"][k], "receipt identity")
        return rec

    if key in REUSE:
        row = receipt(key)
        if key == "compile":
            f = relay.rf_bridge26.library(old)
            check(sha(f) == row["binary"], "binary drift")
            dst = folder/"guarded.so"
            shutil.copyfile(f, dst)
            check(sha(dst) == row["binary"], "binary transfer")
            result = dict(eligible=True, binary=row["binary"], generation=row["generation"])
        elif key.startswith("fit-"):
            _, h = relay.frozen_fit(root, row["job"]["code"])
            check(h == row["fit"], "fit drift")
            result = dict(eligible=True, fit=h, calibration=relay.EXCHANGE)
        else:
            check(row["injected"] and row["selected"] == relay.choose_route(row["tested"], True),
                  "unverified route choice")
            result = dict(eligible=True, selected=row["selected"], tested=row["tested"], injected=True)
    else:
        check(key in RECHECK, "unexpected replay")
        log = original_file(old, idx, "logs/"+key+".log")
        check("multiple values for keyword argument 'seconds'" in log.read_text(), "different failure")
        used[log.name] = sha(log)
        pairs = []
        if key.startswith("equivalence"):
            for layout in ("waves", "dynamic"):
                rel = f"runs/{key}/{layout}"
                pairs.append((rel, load(rel+"/training.json"), 4))
        else:
            for name in relay.design()[key]["needs"]:
                pairs.append(("runs/"+name, receipt(name), 64))
        inputs = []
        for rel, rec, steps in pairs:
            check(rec["decisions"] == 24*steps*32*512 and rec["eligible"], "old work")
            trajectory = load(rel+"/trace.json")["trajectory"]
            ids = set(map(str, relay.IDS))
            check(ids == trajectory.keys() == rec["outputs"].keys() and
                  all(len(x) == steps for x in trajectory.values()), "incomplete trace")
            for s, out in rec["outputs"].items():
                ck = out["checkpoint"]
                filename = f"{rel}/policies/{s}/update-{448+steps:06d}.pt"
                check(ck["name"] == Path(filename).name and
                      sha(original_file(old, idx, filename)) == ck["sha256"], "checkpoint")
                used[filename] = ck["sha256"]
            inputs.extend((old/rel, rec))
        result = relay.compare_runs(*inputs)
    return dict(result, previous_task=key, previous_plan=OLD, source_files=used,
                recomputed_without_training=True)


def measure(root, folder, job):
    if job["kind"] in ("reuse", "recheck"):
        return recover(root, folder, job)
    return relay.measure(root, folder, job)
