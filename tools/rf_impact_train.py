"""Same PPO and receipt conventions as cost21, with private graphs and optional early pulses."""
import os
from pathlib import Path
import sys
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"scripts"),str(ROOT/"tools")]
from tools import rf_cost_train as budget,rf_impact_exec as engine,rf_fuse_queue as prior
from tools.rf_world_state import check,load,digest
from robofidelity import private21 as policy,deep21,impact_specs as specs

old=budget.old
t=old.t


def scheduler(frozen,spec):
    parent=budget.allocator(frozen)
    class Impact(parent):
        @t.no_grad()
        def choose(self):
            if self.arm not in specs.BURSTS:return super().choose()
            j=self.idx%32
            check(len(self.queue)==self.width,"partial pulse")
            if j==0:
                self.noise=t.stack([t.rand((32,512),device="cuda",generator=g) for g in self.rng],1)
            score=self.noise[j]
            if self.idx<4*32 and self.arm!="L_draw":
                x=old.behavior.features(*(t.cat(v) for v in zip(*self.queue)))
                if self.arm=="L_evt4":
                    score=(2*x[:,0]+x[:,1]).view(self.width,512)+.001*score
                else:
                    p,g,h=[old.prev.predict(x,head).view(self.width,512) for head in self.heads]
                    p=p.clamp(0,1)
                    score=p*g.clamp_min(0)-(1-p)*h.clamp_min(0)
            selected=self.buffer[j]
            self.stats[j].copy_(self.cost.choose(score,self.idx,selected))
            self.queue.clear()
            self.idx+=1
            self.world_steps+=62.5
            return selected.flatten()

        def record(self,plant):
            super().record(plant)
            self.plant=plant

        def finish(self,update):
            row=super().finish(update)
            w=self.cost.window
            expected=32*update*(w-1)//w if spec["reuse"] else 32*update
            sim=self.plant
            check(sim.reads==expected and len(sim.route_log)==32*update and
                  sim.route_log[-32:]==[sum(v) for v in row["quota"]],"count protocol")
            row.update(host_width_reads=sim.reads,captured_pairs=len(sim.cache))
            if update==spec["updates"]:sim.verify_slots()
            return row
    return Impact


def train(root,name,spec):
    t.set_num_threads(1)
    if "executor" not in spec:
        check(spec["arm"] not in policy.POLICIES and spec["arm"] not in specs.BURSTS,"executor required")
        with prior.configure(old,spec),patch.object(old,"fuse_line",deep21):old.train(root,name,spec)
        return
    check(spec["updates"] in (2,24,512) and spec["layout"]=="dual" and not spec["legacy"],"impact worker")
    base=root.parent/"cost21"
    frozen,routes=budget.routes_for(base,spec)
    original=old.base.signatures
    def provenance():
        return dict(original(),budget=digest(budget.__file__),allocation=digest(policy.__file__),
                    driver_impact=digest(__file__),impact_engine=digest(engine.__file__),
                    meter=digest(base/"results/meter.json"),intervention=digest(specs.__file__))
    with patch.dict(policy.POLICIES,{k:(1,0.,0.) for k in specs.BURSTS}):
        w=policy.POLICIES[spec["arm"]][0]
        impl=engine.implement(root,spec["executor"],window=w,known=spec["reuse"])
        with patch.object(old,"Lean",scheduler(frozen,spec)),patch.object(old,"validate",budget.validate), \
             patch.object(old,"fuse_line",deep21),patch.object(old.base,"signatures",provenance), \
             patch.object(budget,"routes_for",lambda r,s:(frozen,routes)), \
             patch.object(old.execute,"implementation",lambda r,layout:impl):
            old.train(root,name,spec)


if __name__=="__main__":
    check(__debug__ and os.getenv("CODEX_HOOK")=="0" and not os.getenv("W61_SLOTS"),"private worker")
    root=Path(sys.argv[1])
    name=sys.argv[2]
    train(root,name,load(root/"specs"/(name+".json")))
