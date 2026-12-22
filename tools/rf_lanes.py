"""Run a registered task graph in tmux with nobody watching.

A task is ready when its inputs exist and finished when its receipt exists. The clock decides nothing: there is no
deadline, no time limit and no kill. A failure stops only what depends on it, every other branch goes on. The launcher
may be stopped and started again at any moment, running children are recognised by pid and start time.

    python -B -u tools/rf_lanes.py PLAN.json run          in tmux
    python -B tools/rf_lanes.py PLAN.json status          one page, from any shell, at any time
    python -B tools/rf_lanes.py PLAN.json brief [SINCE]   finished, negative, failed and running work for the daily log
    python -B tools/rf_lanes.py PLAN.json retry ID...     forget the failures of these tasks
    touch ROOT/PAUSE                                      start nothing new, running work continues

Plan (rf.lanes.v1): root, repo, names (values for {name} in commands), env, capacity {gpu, judge, cores}, min_free_gib,
gpu_after (a condition that hands the GPU over), tasks. A task has id, stage, asks, lane (gpu, judge or cpu), run, done and
optionally cores, alone, needs, after, when, hold, ok, resume, fresh, tries, frees.
  needs  these tasks succeeded            after  these tasks ended, in whatever way
  when   conditions; false means skipped  hold   a condition that waits, used for the owner's decisions
  ok     condition on the receipt; false is a negative result, which is an answer and not an error
  resume {if, add}: extra arguments when that file exists; fresh: folder set aside before a start from zero
A condition is [file#key.path, op, value]. An argument @file#key.path is replaced by that value at launch.
"""
from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import hashlib
import json
import operator
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

TZ = dt.timezone(dt.timedelta(hours=8))
OPS = {"==": operator.eq, "!=": operator.ne, ">=": operator.ge, "<=": operator.le, ">": operator.gt, "<": operator.lt,
       "in": lambda a, b: a in b}
ENDED = ("done", "negative", "failed", "blocked", "skipped")
WORDS = dict(done="完成", negative="得到否定答案", failed="失败", blocked="被前置项挡住", skipped="条件不成立，跳过", running="运行中",
             waiting="等待")


def now():
    return dt.datetime.now(TZ).isoformat(timespec="seconds")


def save(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name+".partial")
    with tmp.open("w", encoding="utf8", newline="\n") as f:
        json.dump(row, f, ensure_ascii=False, indent=1, sort_keys=True)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def born(pid):
    """Start time in clock ticks, or None when the process is gone or a zombie."""
    try:
        rest = Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()
    except OSError:
        return None
    return None if rest[0] in "ZX" else rest[19]


class Graph:
    def __init__(self, path):
        self.path = Path(path).resolve()
        self.raw = self.path.read_bytes()
        p = self.p = json.loads(self.raw)
        if p["schema"] != "rf.lanes.v1":
            raise ValueError("plan schema")
        self.root, self.repo = Path(p["root"]), Path(p["repo"])
        self.tasks = {x["id"]: x for x in p["tasks"]}
        if len(self.tasks) != len(p["tasks"]):
            raise ValueError("duplicate task id")
        seen = set()
        for k, x in self.tasks.items():
            for other in (*x.get("needs", ()), *x.get("after", ())):
                if other not in seen:
                    raise ValueError(f"{k}: {other} must be listed earlier")
            if x["lane"] not in ("gpu", "judge", "cpu"):
                raise ValueError(k+": lane")
            seen.add(k)
        self.names = dict(p.get("names", {}), root=str(self.root), repo=str(self.repo))
        self.state = {k: self.load(k) for k in self.tasks}
        self.check_pins()

    def check_pins(self):
        for k,h in self.p.get("pins",{}).items():
            if hashlib.sha256((self.repo/k).read_bytes()).hexdigest()!=h:
                raise ValueError("source changed "+k)

    # -- values
    def value(self, ref):
        file, _, key = ref.partition("#")
        x = json.loads((self.root/file).read_text(encoding="utf8"))
        for k in filter(None, key.split(".")):
            x = x[int(k)] if isinstance(x, list) else x[k]
        return x

    def holds(self, c):
        return OPS[c[1]](self.value(c[0]), c[2])

    def fill(self, s):
        if s.startswith("@"):
            v = self.value(s[1:])
            return ",".join(map(str, v)) if isinstance(v, list) else str(v)
        for k, v in self.names.items():
            s = s.replace("{"+k+"}", v)
        return s

    # -- state files
    def file(self, k):
        return self.root/"state"/(k+".json")

    def load(self, k):
        f = self.file(k)
        return json.loads(f.read_text(encoding="utf8")) if f.exists() else dict(state="waiting", tries=0)

    def put(self, k, state, **more):
        s = self.state[k]
        changed = s["state"] != state
        s.update(more, state=state)
        save(self.file(k), s)
        if changed:
            row = dict(at=now(), task=k, stage=self.tasks[k]["stage"], state=state, note=s.get("note", ""))
            with (self.root/"events.jsonl").open("a", encoding="utf8", newline="\n") as f:
                f.write(json.dumps(row, ensure_ascii=False)+"\n")
            print(row["at"], WORDS[state], k, row["note"], flush=True)

    def receipt(self, k):
        """None while there is no receipt, else whether the answer is positive."""
        x = self.tasks[k]
        if not (self.root/x["done"]).exists():
            return None
        return all(self.holds([x["done"]+"#"+c[0], *c[1:]]) for c in x.get("ok", ()))

    # -- one pass
    def poll(self, kids):
        for k, s in self.state.items():
            if s["state"] != "running":
                continue
            kid = kids.get(k)
            if kid is not None:
                code = kid.poll()
                if code is None:
                    continue
                kids.pop(k)
            elif born(s["pid"]) == s["born"]:
                continue
            else:
                code = None
            answer = self.receipt(k)
            if answer is not None and code in (0, None):
                self.put(k, "done" if answer else "negative", ended=now(), code=code, note="")
            elif s["tries"] >= self.tasks[k].get("tries", 3):
                self.put(k, "failed", ended=now(), code=code, note=f"exit {code}, see {s['log']}")
            else:
                self.put(k, "waiting", code=code, note=f"exit {code}, will try again")

    def settle(self):
        """Resolve everything that can be resolved without starting a program. Returns ready ids and reasons for waiting."""
        ready, why = [], {}
        for k, x in self.tasks.items():
            s = self.state[k]
            if s["state"] == "blocked" and not any(self.state[n]["state"] in ("failed", "blocked", "negative", "skipped")
                                                   for n in x.get("needs", ())):
                self.put(k, "waiting", note="")
            if s["state"] != "waiting":
                continue
            answer = self.receipt(k) if not s["tries"] and not self.p.get("strict_edges") else None
            if answer is not None:
                self.put(k, "done" if answer else "negative", note="receipt was already there")
                continue
            bad = [n for n in x.get("needs", ()) if self.state[n]["state"] in ENDED and self.state[n]["state"] != "done"]
            if bad:
                self.put(k, "blocked", note="needs "+", ".join(bad))
                continue
            open_ = [n for n in x.get("needs", ()) if self.state[n]["state"] != "done"]
            open_ += [n for n in x.get("after", ()) if self.state[n]["state"] not in ENDED]
            if open_:
                why[k] = "等 "+", ".join(open_[:3])+(f" 等 {len(open_)} 项" if len(open_) > 3 else "")
                continue
            try:
                if self.p.get("strict_edges") and not s["tries"]:
                    answer=self.receipt(k)
                    if answer is not None:
                        self.put(k,"done" if answer else "negative",note="verified existing result")
                        continue
                if not all(self.holds(c) for c in x.get("when", ())):
                    self.put(k, "skipped", note="condition not met")
                    continue
                if "hold" in x and not self.holds(x["hold"]):
                    why[k] = "等项目负责人决定 "+x["hold"][0]
                    continue
            except (OSError, KeyError, IndexError, ValueError, TypeError) as e:
                why[k] = f"条件尚不可读 {type(e).__name__}"
                if "hold" in x:
                    why[k] = "等项目负责人决定 "+x["hold"][0]
                continue
            ready.append(k)
        return ready, why

    def launch(self, k):
        x, s = self.tasks[k], self.state[k]
        self.check_pins()
        argv = [self.fill(a) for a in x["run"]]
        more = x.get("resume")
        if more and (self.root/more["if"]).exists():
            argv += [self.fill(a) for a in more["add"]]
        elif "fresh" in x and (self.root/x["fresh"]).exists():
            old = self.root/x["fresh"]
            n = 1
            while old.with_name(f"{old.name}.aside{n}").exists():
                n += 1
            old.rename(old.with_name(f"{old.name}.aside{n}"))
        log = self.root/"logs"/(k+".log")
        log.parent.mkdir(parents=True, exist_ok=True)
        (self.root/x["done"]).parent.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ)
        env.update((a, self.fill(b)) for a, b in (*self.p.get("env", {}).items(), *x.get("env", {}).items()))
        if x["lane"] == "cpu":
            env.update(CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS=str(max(1,x.get("cores", 1))))
        with log.open("ab") as f:
            f.write(f"\n== {now()} {json.dumps(argv, ensure_ascii=False)}\n".encode())
            f.flush()
            work=self.root/"work"/k if self.p.get("isolated_logs") else self.repo
            if work!=self.repo:work.mkdir(parents=True,exist_ok=True)
            kid = subprocess.Popen(argv, cwd=work, env=env, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        self.put(k, "running", tries=s["tries"]+1, pid=kid.pid, born=born(kid.pid), argv=argv, log=str(log), began=now(), note="")
        return kid

    def choose(self, ready, why):
        """What fits now. The first GPU task that has to wait for the card reserves it, so exclusive timing is not starved."""
        cap = self.p["capacity"]
        busy = [self.tasks[k] for k, s in self.state.items() if s["state"] == "running"]
        cores = cap["cores"]-sum(b.get("cores", 1) for b in busy if b["lane"] == "cpu")      # GPU lanes have their own cores
        free = shutil.disk_usage(self.root).free/2**30
        handed, reserved = True, False
        if "gpu_after" in self.p:
            try:
                handed = self.holds(self.p["gpu_after"])
            except (OSError, KeyError, ValueError):
                handed = False
        out = []
        for k in ready:
            x = self.tasks[k]
            need = x.get("cores", 1)
            if free < self.p.get("min_free_gib", 40) and not x.get("frees"):
                why[k] = f"磁盘只剩 {free:.0f} GiB"
                continue
            if x["lane"] != "cpu":
                gpu = [b for b in busy if b["lane"] != "cpu"]
                full = sum(b["lane"] == x["lane"] for b in gpu) >= cap[x["lane"]]
                clash = any(b.get("alone") for b in gpu) or bool(x.get("alone") and gpu)
                if not handed:
                    why[k] = "显卡还没有交接 "+self.p["gpu_after"][0]
                    continue
                if reserved or full or clash:
                    why[k] = "等显卡"
                    reserved = reserved or bool(x.get("alone")) and not full
                    continue
                if not gpu and foreign(self.p.get("gpu_idle_mib", 1500)):
                    why[k] = "显存被别的程序占用"
                    continue
            elif need > cores:
                why[k] = "等 CPU 核"
                continue
            else:
                cores -= need
            busy.append(x)
            out.append(k)
        return out


def tail(path):
    """Last non-empty line and minutes since the last write."""
    try:
        with open(path, "rb") as f:
            f.seek(max(0, os.fstat(f.fileno()).st_size-4000))
            text = f.read().decode("utf8", "replace")
        return [z for z in text.splitlines() if z.strip()][-1][:160], (time.time()-os.stat(path).st_mtime)/60
    except (OSError, IndexError):
        return "", 0.


def foreign(limit):
    """True when the card holds memory although none of our tasks runs. Containers often hide foreign pids, memory shows them."""
    try:
        text = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
        return int(text.split()[0]) > limit
    except (OSError, IndexError, ValueError):
        return True


def meter(g):
    """One line a minute: how busy the card and the cores really are. Only a record, nothing is decided from it."""
    f = g.root/"usage.csv"
    if f.exists() and time.time()-f.stat().st_mtime < 60:
        return
    try:
        text = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,power.draw", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
        card = [x.strip() for x in text.splitlines()[0].split(",")]
    except (OSError, IndexError):
        card = ["", "", ""]
    lanes = [g.tasks[k]["lane"] for k, s in g.state.items() if s["state"] == "running"]
    fresh = not f.exists()
    with f.open("a", encoding="utf8", newline="\n") as out:
        if fresh:
            out.write("at,gpu_percent,gpu_mib,watt,load1,gpu_tasks,judge_tasks,cpu_tasks\n")
        out.write(",".join([now(), *card, f"{os.getloadavg()[0]:.1f}", *[str(lanes.count(k)) for k in ("gpu", "judge", "cpu")]])+"\n")


def page(g, why):
    stages, rows = {}, []
    for k, x in g.tasks.items():
        stages.setdefault(x["stage"], []).append(g.state[k]["state"])
    heads = ("done", "running", "waiting", "negative", "skipped", "blocked", "failed")
    rows += [f"# 自动推进状态 {now()}", "", "| 阶段 | "+" | ".join(WORDS[h] for h in heads)+" |", "|---|"+"---:|"*len(heads)]
    rows += [f"| {s} | "+" | ".join(str(v.count(h)) for h in heads)+" |" for s, v in stages.items()]
    disk = shutil.disk_usage(g.root)
    rows += ["", f"磁盘剩余 {disk.free/2**30:.0f} GiB。"+("已暂停启动新任务。" if (g.root/"PAUSE").exists() else "")]
    live = [k for k, s in g.state.items() if s["state"] == "running"]
    rows += ["", "## 正在运行", ""]
    for k in live:
        s = g.state[k]
        last, quiet = tail(s["log"])
        rows.append(f"- `{k}` {g.tasks[k]['asks']}（{g.tasks[k]['lane']}，自 {s['began'][5:16]}，日志 {quiet:.0f} 分钟前更新）：{last}")
    rows += [] if live else ["- 无"]
    for head, states in (("要处理的失败", ("failed",)), ("否定答案", ("negative",)), ("被挡住", ("blocked",))):
        got = [k for k, s in g.state.items() if s["state"] in states]
        if got:
            rows += ["", "## "+head, ""]+[f"- `{k}` {g.tasks[k]['asks']} {g.state[k].get('note', '')}" for k in got[:30]]
    if why:
        rows += ["", "## 等待原因", ""]+[f"- `{k}` {v}" for k, v in list(why.items())[:25]]
        if len(why) > 25:
            rows.append(f"- 另有 {len(why)-25} 项")
    return "\n".join(rows)+"\n"


def run(path, pause):
    g = Graph(path)
    g.root.mkdir(parents=True, exist_ok=True)
    lock = (g.root/"lanes.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("another launcher owns "+str(g.root))
    kids, told = {}, None
    print(now(), "plan", hashlib.sha256(g.raw).hexdigest()[:16], len(g.tasks), "tasks", flush=True)
    while True:
        raw = g.path.read_bytes()
        if raw != g.raw:
            try:
                fresh = Graph(path)
                for k, s in g.state.items():
                    if s["state"] in ("running", "done", "negative") and fresh.tasks.get(k, {}).get("run") != g.tasks[k]["run"]:
                        raise ValueError(f"{k} has started, its command may not change")
                g = fresh
                print(now(), "plan reloaded", hashlib.sha256(g.raw).hexdigest()[:16], len(g.tasks), "tasks", flush=True)
            except (ValueError, KeyError) as e:
                if told != raw:
                    print(now(), "plan change refused:", e, flush=True)
                told = raw
        g.poll(kids)
        for f in (g.root/"retry").glob("*"):
            if g.state.get(f.name, {}).get("state") == "failed":
                g.put(f.name, "waiting", tries=0, note="retried by hand")
            f.unlink()
        ready, why = g.settle()
        if (g.root/"PAUSE").exists():
            why.update({k: "已暂停" for k in ready})
        else:
            for k in g.choose(ready, why):
                try:
                    kids[k] = g.launch(k)
                except (OSError, KeyError, ValueError, TypeError) as e:
                    g.put(k, "failed", tries=g.state[k]["tries"]+1, note=f"could not start: {type(e).__name__} {e}")
        meter(g)
        text = page(g, why)
        tmp = g.root/"status.md.partial"
        tmp.write_text(text, encoding="utf8")
        tmp.replace(g.root/"status.md")
        if all(s["state"] in ENDED for s in g.state.values()):
            save(g.root/"lanes-complete.json", dict(at=now(), plan=hashlib.sha256(g.raw).hexdigest(),
                 states={k: s["state"] for k, s in g.state.items()}))
            print(now(), "every task has ended", flush=True)
            return
        time.sleep(pause)


def brief(g, since):
    rows = [json.loads(x) for x in (g.root/"events.jsonl").read_text(encoding="utf8").splitlines()]
    rows = [r for r in rows if r["at"] >= since]
    last = {r["task"]: r for r in rows}
    print(f"### {since or '开始'} 至 {now()[:16]} 自动推进记录\n")
    for state in ("done", "negative", "failed", "blocked", "skipped", "running"):
        ids = [k for k, r in last.items() if r["state"] == state]
        if ids:
            print(f"- {WORDS[state]} {len(ids)} 项："+"、".join(f"`{k}`" for k in ids[:40])+("……" if len(ids) > 40 else ""))
            if state in ("negative", "failed"):
                for k in ids:
                    print(f"  - `{k}` {g.tasks[k]['asks']} {last[k]['note']}")
    print("\n数值和解释请从各任务的结果文件读取后再写，这里只列状态。")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("plan", type=Path)
    p.add_argument("mode", choices=("run", "status", "brief", "retry", "check"))
    p.add_argument("rest", nargs="*")
    p.add_argument("--pause", type=float, default=20., help="seconds between two looks at the receipts")
    a = p.parse_args()
    if a.mode == "run":
        run(a.plan, a.pause)
        sys.exit(0)
    g = Graph(a.plan)
    if a.mode == "status":
        f = g.root/"status.md"
        print(f.read_text(encoding="utf8") if f.exists() else page(g, {}))
    elif a.mode == "brief":
        brief(g, a.rest[0] if a.rest else "")
    elif a.mode == "retry":
        (g.root/"retry").mkdir(exist_ok=True)
        for k in a.rest:
            if k not in g.tasks:
                raise SystemExit("unknown task "+k)
            (g.root/"retry"/k).touch()
    else:
        print(len(g.tasks), "tasks", {s: sum(x["stage"] == s for x in g.tasks.values()) for s in dict.fromkeys(x["stage"] for x in g.tasks.values())})
