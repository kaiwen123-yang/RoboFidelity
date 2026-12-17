"""Stages 2–3: do the Newton budget rankings survive 32 actual Adam steps?
In-memory CPU counterfactuals, not new rollouts, deployment, or 512-world training.
"""
import argparse
import copy
from hashlib import sha256
import inspect
import json
import os
from pathlib import Path

import rf_swap_newton as ref

ROOT = ref.ROOT
METHODS = ("low","high","event","velocity","td","score","signed","no_boundary",
           "rnd0","rnd1","rnd2","rnd3")
PERMUTATIONS = (27101, 27102)


def calibrated(args):
    import torch as t
    row, gains = ref.worker((args.root, args.mode, args.low, 16))
    expected = json.loads((args.results / f"{args.mode}-{args.low}.json").read_bytes())
    assert row["panel_sha256"] == expected["development"]["panel_sha256"]
    assert row["outcomes"] == expected["development"]["outcomes"]
    target = t.zeros((416,16),dtype=t.float64)
    for _,at,a,b,d in gains:
        target[at,a] -= d["F"]/2
        target[at,b] += d["F"]/2
    return expected, target


def precomputed_masks(env, dev, z, low, target, expected):
    # Only the verified scoring routine's original selection prefix; assert
    # bitwise identity to the masks that preceded this second experiment.
    source = inspect.getsource(ref.score)
    token = "    diff = [float(signed[at,b]"
    if source.count(token) != 1:
        raise ValueError("selector implementation changed")
    scope = dict(vars(ref))
    exec(compile(source.split(token)[0]+"    return masks\n","<selection-only>","exec"),scope)
    masks = scope["score"](env,dev,z,low,target,[])
    for k in METHODS:
        assert sha256(masks[k].numpy().tobytes()).hexdigest() == expected[k]["mask_sha256"], k
    return {k:masks[k] for k in METHODS}


def update(env, z, start, ids, td, lab):
    import torch as t
    from torch.distributions import Normal
    from p07.objectives import curvature
    actor,critic,aux = (copy.deepcopy(env[k]) for k in ("actor","critic","aux"))
    ls = env["ls"].detach().clone().requires_grad_(True)
    params = [*actor.parameters(), *critic.parameters(), ls, *aux.parameters()]
    optim = t.optim.Adam(params)
    optim.load_state_dict(copy.deepcopy(env["opt"]))
    assert all(int(optim.state[p]["step"]) == 16384 for p in params)
    cut = slice(start,start+32)
    x = z["obs"][cut].flatten(0,1)
    a = z["raw"][cut].flatten(0,1)
    done = t.zeros(512,dtype=t.bool)
    with t.no_grad():
        logp = Normal(actor(x),ls.exp()).log_prob(a).sum(1)
        old = z["old"][cut]
        gae = td.clone()
        for i in range(30,-1,-1):
            gae[i] += .99*.95*gae[i+1]
        values = (gae+old).flatten()
        adv = values-old.flatten()
        adv = (adv-adv.mean())/(adv.std()+1e-8)
        before = t.nn.utils.parameters_to_vector(actor.parameters()).clone()
    for rows in ids:
        obs=x[rows]
        pi=Normal(actor(obs),ls.exp())
        ratio=(pi.log_prob(a[rows]).sum(1)-logp[rows]).exp()
        surrogate=-t.minimum(ratio*adv[rows],ratio.clamp(.8,1.2)*adv[rows]).mean()
        loss=surrogate+.5*(critic(obs).flatten()-values[rows]).square().mean()-.002*pi.entropy().sum(1).mean()
        prediction=aux(t.cat((actor[:-1](obs),a[rows].tanh()),1))
        loss=loss+.30*(prediction-lab.flatten(0,1)[rows]).square().mean()
        loss=loss+.25*curvature(actor,x,rows,done,16,env["scale"])
        optim.zero_grad(set_to_none=True)
        loss.backward()
        t.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        optim.step()
    assert len(ids)==32 and all(int(optim.state[p]["step"]) == 16416 for p in params)
    with t.no_grad():
        return (t.nn.utils.parameters_to_vector(actor.parameters())-before).double()


def analyze(args):
    import torch as t
    t.set_num_threads(1)
    t.use_deterministic_algorithms(True)
    target_path = args.calibration
    if args.offset==16:
        _, scores=calibrated(args)
        with target_path.open("x") as f:
            json.dump(scores.tolist(),f,allow_nan=False)
        return
    src=args.results/f"{args.mode}-{args.low}.json"
    prev=json.loads(src.read_bytes())
    target=t.tensor(json.loads(target_path.read_bytes()),dtype=t.float64)
    panel=prev["held_out"][str(args.offset)]
    env=ref.frozen()
    dev,dh=ref.panel(args.root,args.mode,args.low,16,development=True)
    z,zh=ref.panel(args.root,args.mode,args.low,args.offset)
    assert dh==prev["development"]["panel_sha256"] and zh==panel["panel_sha256"]
    masks=precomputed_masks(env,dev,z,args.low,target,panel["choices"])
    runs=[]
    for start in range(0,416,32):
        s=slice(start,start+32)
        def get(k):
            return z[k+"td"][s], z[k+"lab"][s]
        lo,hi=get(args.low),get("N8")
        td,lab=get("N12")
        inputs={"N12":(td,lab),"N10":get("N10"),"only_labels":(td,lo[1]),
                "only_td":(lo[0],lab)}
        sw=1.6*(z[args.low+"sw"][s]-z["N12sw"][s])*(~z["stop"][s])
        inputs["only_swap"]=(td+sw,lab)
        inputs["except_swap"]=(lo[0]-sw,lo[1])
        for k,mask in masks.items():
            inputs[k]=(t.where(mask[s],hi[0],lo[0]),t.where(mask[s,:,None],hi[1],lo[1]))
        for seed in PERMUTATIONS:
            rng=t.Generator().manual_seed(seed+1000*start)
            ids=t.stack([t.randperm(512,generator=rng) for _ in range(4)]).reshape(32,64)
            delta={k:update(env,z,start,ids,*pair) for k,pair in inputs.items()}
            if not runs:
                assert t.equal(delta["N12"],update(env,z,start,ids,td,lab))
            rows={}
            for r in ("N12","N10"):
                norm=float(delta[r].norm())
                assert norm>1.e-10
                rows[r]=dict(norm=norm,relative_pct={k:100*float((v-delta[r]).norm())/norm
                                                      for k,v in delta.items()})
            runs.append(dict(start=start,permutation=seed,**rows))
        print(args.mode,args.low,args.offset,start,flush=True)
    report=dict(schema="rf.replay32.v1",mode=args.mode,low=args.low,offset=args.offset,
                input_digest=zh,development=dh,reference_report=ref.sha(src),
                source=ref.sha(Path(__file__)),scoring=ref.sha(Path(ref.__file__)),calibration=ref.sha(target_path),
                steps=[16384,16416],batch=[32,16],minibatch=64,epochs=4,
                matched_masks=list(masks),torch=str(t.__version__),runs=runs)
    with args.out.open("x") as f:
        json.dump(report,f,separators=(",",":"),allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--results",type=Path,required=True)
    p.add_argument("--mode",choices=("coupled","peak"),required=True)
    p.add_argument("--low",choices=("N4","N6"),required=True)
    p.add_argument("--offset",choices=(16,32,48,64),type=int,required=True)
    p.add_argument("--calibration",type=Path,required=True)
    p.add_argument("--out",type=Path)
    args=p.parse_args()
    assert __debug__ and (args.offset==16 or args.out is not None)
    os.environ.update(CUDA_VISIBLE_DEVICES="-1",CODEX_HOOK="0",PROBE_POLICY=args.mode,
                      OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")
    analyze(args)
