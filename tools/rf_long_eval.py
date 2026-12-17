"""Evaluate archived paired Go2 coupled actors in the same fixed E12 simulator.

CODEX_HOOK=0 python -B -u tools/rf_long_eval.py --weights MODELS --output NEW

One 384-world inference per actor at every decision. Only the underlying
physics, endpoint capture and reset masks are batched. No training or W61.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import gc
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"scripts")]
from robofidelity.rf_train import inputs, physics, require, sha

MATRIX = "20646db1f5c6269ce1ff2f764c038b471f80f05320bc6a671e37ba0a41de41c2"
N = 384
T = 600


def models(folder, seeds):
    import torch
    frozen = json.loads((ROOT/"data/v3_long/long-F.json").read_bytes())
    targets = {x["seed"]:x for x in frozen["records"] if x["arm"] == "coupled"}
    result = []
    for seed in seeds:
        target = targets[seed]
        for train in ("stock","fixed"):
            name = f"{train}-{seed}"
            path = folder / (name+".pt")
            state = torch.load(path, map_location="cpu", weights_only=True)
            require(state["seed"] == seed and state["update"] == 512 and state["arm"] == "keep_avg"
                    and state["treatment"] == state["protocol"]["P08_treatment"] == "coupled",
                    "wrong checkpoint type: "+name)
            require(state["initial_sha256"] == target["state"]["initial"] and
                    state["schedule_sha256"] == target["state"]["schedule"], "input drift: "+name)
            h = hashlib.sha256()
            for k,v in sorted(state["actor"].items()):
                require(bool(torch.isfinite(v).all()), "nonfinite actor")
                h.update(k.encode())
                h.update(v.contiguous().numpy().tobytes())
            actor = h.hexdigest()
            require((actor == target["actor_hash"]) == (train == "fixed"), "wrong actor: "+name)
            source = state["source_files"]["source"]
            require((source == frozen["source"]) == (train == "fixed"), "wrong source: "+name)
            result.append((dict(name=name, train=train, seed=seed, source=source, actor=actor,
                                checkpoint=sha(path), initial=state["initial_sha256"],
                                schedule=state["schedule_sha256"]),state["actor"]))
    return result


def tiled(matrix, n):
    import numpy as np
    return {k:np.concatenate([a]*n,axis=a.ndim-1) for k,a in matrix.items()}


def runner(legacy, matrix, observe):
    """Preserve the frozen loop through the final synchronization, then split its arrays."""
    src = inspect.getsource(legacy.run_panel)
    end = "    M.update({k:x.cpu().numpy()"
    require(src.count(end) == 1, "unexpected panel code")
    src = src[:src.index(end)] + """    return dict(q0=q0,v0=v0,pose=pose,vel=vel,ctrl=ctrl,warning=warnings,
                first=first,reason=why,mirror_mse=symmetry),elapsed
"""
    ns = dict(vars(legacy), matrix=lambda _:matrix, observation=observe)
    exec(compile(src,"<rf-e12-panel>","exec"),ns)
    return ns["run_panel"]


def rollout(cfg, trials, matrix):
    import torch
    from p03 import cmd_bandwidth, cmd_common, cmd_eval
    from p04.e12_train import channels
    width = N*len(trials)
    sim = cmd_common.Plant(width,cfg)
    networks = []
    for meta, state in trials:
        actor = cmd_common.net(12)
        actor.load_state_dict(state, strict=True)
        networks.append(actor.eval())

    def predict(x):
        return torch.cat([model(chunk) for model,chunk in zip(networks,x.split(N),strict=True)])

    # The frozen E11 identity arm leaves requests unchanged. Reuse its
    # recorder with only N generalized and add the native torque channel.
    class Monitor(cmd_bandwidth.Recorder):
        def __init__(self,plant):
            with patch.object(cmd_bandwidth,"N",width):
                super().__init__(plant)
            self.torque = self.wp.to_torch(plant.data.actuator_force)
            require(self.torque.shape == (width,12),"torque layout")
            self.sample["torque"] = torch.empty_like(self.sample["ctrl"])

        def capture_launch(self,graph):
            super().capture_launch(graph)
            self.sample["torque"][self.count-1].copy_(self.torque)

    sim.wp = Monitor(sim)
    previous = sim.v[:,3:6].clone()
    seen = torch.empty(T,width,15,device="cuda")
    requests = torch.empty(T,width,12,device="cuda")
    ticks = 0
    old_reset, old_step = sim.reset, sim.step

    def reset(mask):
        old_reset(mask)
        previous[mask] = sim.v[mask,3:6]

    def step(action,bias,down):
        requests[ticks-1].copy_(action)
        return old_step(action,bias,down)

    def observe(qj,vj,current,err,last,cmd,phase,unused):
        nonlocal ticks
        gyro, feedback = channels("keep_avg",current,previous,last)
        x = cmd_common.observation(qj,vj,gyro,err,feedback,cmd,phase,"track")
        previous.copy_(current)
        seen[ticks,:,:3].copy_(x[:,24:27])
        seen[ticks,:,3:].copy_(x[:,28:40])
        ticks += 1
        return x

    sim.reset, sim.step = reset, step
    panel = runner(cmd_eval,tiled(matrix,len(trials)),observe)
    records, elapsed = panel(sim,predict,"track","commands",None)
    require(ticks == T and sim.wp.count == 10*T, "incomplete recording")
    signals = dict(sim.wp.sample,warning=sim.wp.warn)
    limits = [v.cpu().numpy() for v in (sim.neutral,sim.lo,sim.hi)]
    print("physics complete",width,round(elapsed,2),"s",flush=True)
    return records, signals, requests, seen, limits, elapsed


def extract(recorded, lane, matrix, cfg):
    import numpy as np
    from p04.e12_eval import verify_matrix
    rows, signals, requests, seen, limits, elapsed = recorded
    sl = slice(N*lane,N*(lane+1))
    def copy(x):
        return x.contiguous().cpu().numpy()
    x = dict(matrix)
    for k,v in rows.items():
        x[k] = copy(v[sl] if k in ("first","reason","q0","v0") else v[:,sl])
    require(verify_matrix(x,"straight") == MATRIX, "changed matrix")
    native = {k:copy(v[:,sl]) for k,v in signals.items()}
    raw, trace = copy(requests[:,sl]),copy(seen[:,sl])
    for key, target in (("qpos","pose"),("qvel","vel"),("ctrl","ctrl"),("warning","warning")):
        require(np.array_equal(native[key][9::10],x[target],equal_nan=True),"feedback clock drift")
    live = np.arange(T)[:,None] <= x["first"][None,:]
    gyro = np.concatenate((x["v0"][None,:,3:6],x["vel"][:-1,:,3:6]))
    gyro = .5*(gyro+np.concatenate((gyro[:1],gyro[:-1])))
    previous = np.zeros_like(raw)
    previous[1:] = raw[:-1]
    require(np.array_equal(trace[:,:,:3][live],gyro[live]) and
            np.array_equal(trace[:,:,3:][live],previous[live]),"observation mismatch")
    neutral,lo,hi = limits
    desired = neutral+np.asarray(cfg["action_scale"],np.float32)*raw
    desired[:,:,::3] += x["bias"].astype(np.float32)[:,:,None]
    error = float(np.max(np.abs(np.clip(desired,lo,hi)[live]-x["ctrl"][live])))
    require(error < 3e-5 and all(np.array_equal(native["ctrl"][j::10][live],x["ctrl"][live])
                                  for j in range(9)), "held target mismatch")
    native.update(normalized_actor=raw,dt=.002,gyro_and_feedback=trace)
    return x,native,dict(obs_verified=int(live.sum()),max_target_error_rad=error)


@contextmanager
def model_paths(gpu, base):
    from p03 import e11_work
    original = gpu.mj.MjModel
    class WorkModel:
        @staticmethod
        def from_xml_path(file):
            require(Path(file) == gpu.XML, "unverified XML")
            text = gpu.XML.read_text().replace("/root/autodl-tmp/MCP-RL/work/assets/go2/",
                                               str(base/"MCP-RL/work/assets/go2")+"/")
            return original.from_xml_string(text)
    with patch.object(e11_work, "XML", gpu.XML), patch.object(gpu.mj, "MjModel", WorkModel):
        yield


def score(recorded, lane, matrix, cfg, meta, tmp):
    import numpy as np
    from p07.panel import locked_score
    x, native, checks = extract(recorded,lane,matrix,cfg)
    with tempfile.TemporaryDirectory(dir=tmp,prefix="rf-long-") as folder:
        src, out = Path(folder)/"recordings",Path(folder)/"score"
        src.mkdir()
        np.savez(src/"commands.npz",**x,hz=50)
        np.savez(src/"native500.npz",**native)
        hashes = {k:hashlib.sha256(native[k]).hexdigest() for k in
                  ("qpos","qvel","ctrl","fz","torque","normalized_actor","warning")}
        del native, x
        summary = locked_score(src,out)
        keys = ("world","stop","restart","first","reason","full","before","dense_settled",
                "speed","progress","position_ok","post_switch_count","exchange_joint",
                "post_position_m","post_work_J")
        with np.load(out/"cases.npz",allow_pickle=False) as z:
            cases = {k:[None if isinstance(v,float) and not np.isfinite(v) else v
                        for v in z[k].tolist()] for k in keys}
    require(cases["world"] == list(range(64,384)) and
            sum(cases["exchange_joint"]) == summary["stops"]["exchange_joint"],"case accounting")
    return dict(meta,**checks,lane=lane,strict=sum(cases["exchange_joint"]),stops=summary["stops"],
                all384=summary["all384"],by_group=summary["by_group"],cases=cases,
                trace_sha256=hashes,physics_steps_including_excluded_tail=N*T*100)


def save(output, name, value):
    file = output / name
    temp = file.with_suffix(".tmp")
    temp.write_text(json.dumps(value,allow_nan=False,sort_keys=True,separators=(",",":"))+"\n")
    temp.replace(file)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--assets",type=Path,default=Path(os.getenv("RF_FIXTURE_ROOT",ROOT/"assets/go2")))
    p.add_argument("--seeds",type=int,nargs="+",choices=range(8011,8017),default=list(range(8011,8017)))
    p.add_argument("--batch",type=int,default=12,choices=range(1,13))
    p.add_argument("--tmp",type=Path,help="Existing location for one transient 384-world trace")
    p.add_argument("--check-inputs",action="store_true")
    args = p.parse_args()
    require(len(set(args.seeds)) == len(args.seeds),"duplicate seed")
    base = args.assets.resolve()
    cfg, source = inputs(base)
    if args.check_inputs:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    import torch
    import numpy as np
    import mujoco, mujoco_warp, warp
    from p02x import gpu
    from p03 import cmd_eval
    from p04.e12_eval import schedule
    torch.set_num_threads(1)
    require((mujoco.__version__,mujoco_warp.__version__,warp.__version__) ==
            ("4.0.0","4.0.0","1.20.0"),"require pinned simulation stack")
    weights = models(args.weights,args.seeds)
    config = ROOT/"data/restart_cross"
    require(sha(config/"evaluation-repair.json") ==
            "6f54073a651520e90e6a49d1e44e4cccdd36471e4edf911f78abf9ff85d96894","changed E12 input")
    with patch.object(cmd_eval,"PLAN",config):
        matrix = schedule("straight")
        if args.check_inputs:
            print("verified",len(weights),"actors")
            return
        require(os.getenv("CODEX_HOOK") == "0" and not os.getenv("W61_SLOTS"),"standalone run only")
        warp.config.quiet = True
        if os.getenv("WARP_CACHE_PATH"):
            warp.config.kernel_cache_dir = os.environ["WARP_CACHE_PATH"]
        out = args.output
        out.mkdir(parents=True,exist_ok=False)
        start = time.perf_counter()
        report = dict(schema="rf-long-eval-1",script=sha(__file__),source=source,
                      panel="straight",arm="coupled",solver="fixed",matrix=MATRIX,
                      device=torch.cuda.get_device_name(0),torch=str(torch.__version__),numpy=np.__version__,
                      mjwarp=mujoco_warp.__version__,warp=warp.__version__,mujoco=mujoco.__version__,
                      seeds=args.seeds,batch=args.batch,training_updates=0,models=[],waves=[])
        with physics(gpu,base,"fixed") as counts:
            for i in range(0,len(weights),args.batch):
                trials = weights[i:i+args.batch]
                print("starting",[m["name"] for m,_ in trials],flush=True)
                recorded = rollout(cfg,trials,matrix)
                report["waves"].append(dict(worlds=N*len(trials),loop_s=recorded[-1],
                                             names=[m["name"] for m,_ in trials]))
                with model_paths(gpu,base):
                    for lane,(meta,_) in enumerate(trials):
                        row = score(recorded,lane,matrix,cfg,meta,args.tmp)
                        file = meta["name"]+".json"
                        save(out,file,row)
                        print(meta["name"],row["strict"],row["all384"],flush=True)
                        report["models"].append(dict(meta,strict=row["strict"],all384=row["all384"],sha256=sha(out/file)))
                del recorded
                gc.collect()
                torch.cuda.empty_cache()
        report.update(construction_calls=counts,elapsed_s=time.perf_counter()-start)
        save(out,"summary.json",report)
        print("finished",len(weights),round(report["elapsed_s"],2),"s",flush=True)


if __name__ == "__main__":
    main()
