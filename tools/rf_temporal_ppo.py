"""A real first PPO rollout at four fixed time schedules; no policy selection.
Each rollout creates a fresh plant, RNG streams, networks and optimizer.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import sys
import time
import gc
import rf_temporal_control as timing
from robofidelity import rf_train as fit

ORDER=["base","periodic","clustered","low"]
SEEDS=tuple(range(8231,8239))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seeds",type=int,nargs="+",default=SEEDS)
    args=p.parse_args()
    assert __debug__ and os.getenv("CODEX_HOOK")=="0" and not os.getenv("W61_SLOTS")
    root=fit.ROOT
    cfg, provenance=fit.inputs(root/"assets/go2")
    controls=json.loads((root/"data/rf_train/first8.json").read_bytes())
    import torch,warp,mujoco,mujoco_warp
    from p02x import gpu
    from p03 import cmd_common
    from p07 import gait
    from rf_train_compare import load_probe,probe_metrics,stats
    from p08.v3_solver_test import digest
    import numpy as np

    assert (mujoco.__version__,mujoco_warp.__version__,warp.__version__)==("4.0.0","4.0.0","1.20.0")
    torch.set_num_threads(1)
    warp.config.kernel_cache_dir=os.environ["WARP_CACHE_PATH"]
    warp.config.quiet=True
    args.out.mkdir(parents=True,exist_ok=False)
    template=fit.learner_source(True)
    assert template.count("physics_steps=decisions*100")==1
    body=template.replace("physics_steps=decisions*100","physics_steps=physics_count")
    identity=dict(provenance,source=fit.sha(__file__),clock=fit.sha(timing.__file__),
                  learner_sha256=hashlib.sha256(body.encode()).hexdigest())
    for i,seed in enumerate(args.seeds):
        baselines=[r for r in controls["trials"] if r["seed"]==seed and r["solver"]=="fixed"]
        assert len(baselines)==2
        runs={}
        for name in ORDER[i%4:]+ORDER[:i%4]:
            fine=[x for x in timing.fine_steps(name) if x<32]
            budget=512*(32+len(fine))*50
            folder=args.out/f"{seed}-{name}"
            folder.mkdir()
            protocol=dict(project="RF-temporal",P08_treatment="coupled",schedule=name,
                          solver="fixed",updates=1,worlds=512,first_update_probe=True,fine=fine)
            info=dict(id=folder.name,seed=seed,arm="coupled",actual_arm="coupled",protocol=protocol,
                      source_files=identity,driver=identity["source"],device=torch.cuda.get_device_name(0),
                      torch=str(torch.__version__),cuda=torch.version.cuda,warp=warp.__version__,
                      mujoco=mujoco.__version__,mjwarp=mujoco_warp.__version__,xml=cfg["xml_sha256"],
                      python=sys.version.split()[0],simulator_snapshot=False)
            start=time.perf_counter()
            with fit.physics(gpu,root/"assets/go2","fixed") as calls, timing.clock_mode(name) as clocks:
                scope=dict(vars(gait),UPDATES=1,PROTOCOL=protocol,Plant=cmd_common.Plant,physics_count=budget)
                exec(compile(body,"<rf-time-ppo>","exec"),scope)
                path=folder/"first_update.npz"
                row=scope["run"](folder,"coupled",seed,cfg,info,fit.FirstUpdate(path))
                assert len(clocks)==1 and clocks[0][0]==32 and clocks[0][2]<5e-5
            checkpoint=folder/row["checkpoint"]["name"]
            state=torch.load(checkpoint,map_location="cpu",weights_only=True)
            fields=load_probe(folder,row["initial_sha256"])
            actor=np.concatenate([v.numpy().flatten() for v in state["actor"].values()])
            h=hashlib.sha256()
            for key,v in sorted(state["actor"].items()):
                h.update(key.encode())
                h.update(v.numpy().tobytes())
            assert row["optimizer_steps"]==32 and row["physics_steps"]==budget and row["policy_decisions"]==16384
            start_meta=json.loads((folder/"start.json").read_bytes())
            assert all(start_meta[k]==v for k,v in baselines[0]["initial"].items())
            report=dict(mode=name,seed=seed,actor=h.hexdigest(),clocks=clocks,protocol=protocol,
                        setup_and_train_s=time.perf_counter()-start,construction=calls,
                        initial=baselines[0]["initial"],source=identity,arrays=digest(fields),
                        checkpoint=fit.sha(checkpoint),npz=fit.sha(path),log=fit.sha(folder/"progress.jsonl"),
                        counts=row["counts"],physics=budget,actions=row["policy_decisions"],
                        adam=row["optimizer_steps"],speed_mae=row["speed_mae"],reward=row["mean_reward"])
            if name=="base":
                report["matches_prior"]=all(report["actor"]==b["actor_final"] for b in baselines)
                report["probe_matches_prior"]=all(report["npz"]==b["probe_sha256"] for b in baselines)
            runs[name]=(fields,actor,report)
            gait.save(folder/"result.json",report)
            print(seed,name,report["actor"][:12],report["counts"]["exchange_events"],
                  report.get("matches_prior"),clocks,flush=True)
            gc.collect()
        ref,network,_=runs["base"]
        contrast={}
        for name,(fields,actor,report) in runs.items():
            if name=="base":
                continue
            assert np.array_equal(ref["ids"],fields["ids"]) and np.array_equal(ref["raw"][0],fields["raw"][0])
            x=probe_metrics(ref,fields)
            x["actor"]=stats(network,actor)
            x["actor_update"]=stats(ref["update"][:actor.size],fields["update"][:actor.size])
            contrast[name]=x
        output=dict(seed=seed,conditions={k:v[2] for k,v in runs.items()},vs_base=contrast)
        with (args.out/f"seed-{seed}.json").open("x") as f:
            json.dump(output,f,allow_nan=False,separators=(",",":"))
            f.write("\n")
        assert runs["base"][2]["matches_prior"]


if __name__=="__main__":
    main()
