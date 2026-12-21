"""Update-boundary V3 admissions. Matching keys constrain co-location, not private budgets."""
from dataclasses import dataclass

QUOTAS=(0,512,128,256,384,0,128,512,512,256,128,384)


@dataclass(frozen=True)
class Request:
    seed:int
    rounds:int
    quota:int
    arrival:int
    model:str="go2-dense"
    def __post_init__(self):
        if not (self.rounds>0 and self.arrival>=0 and self.quota in range(0,513,128)):
            raise ValueError("invalid request")


def requests(first,scale,flow):
    return [Request(first+i,(3-i//4)*scale,QUOTAS[i],
                    (0 if i in (0,1,2,3,4,5,8,9) else scale if i in (6,7) else 2*scale)
                    if flow else 0) for i in range(12)]


class Pool:
    """Keep any number of pending clients. Dispatch whole eight-slot batches here."""
    def __init__(self,requests,capacity=8,policy="fifo"):
        self.tasks={item.seed:item for item in requests}
        if len(self.tasks)!=len(requests) or policy not in ("fifo","rotate","group"):
            raise ValueError("identity or queue policy")
        self.capacity=capacity
        self.mode=policy
        self.done={k:0 for k in self.tasks}
        self.last={}
        self.history=[]

    def admit(self):
        tick=len(self.history)
        ready=[r for r in self.tasks.values() if r.arrival<=tick and self.done[r.seed]<r.rounds]
        if not ready:return []
        # Within a compatibility class an unfinished learner may move, but its
        # local time and all RNG states travel with it. Long jobs have priority.
        ready.sort(key=lambda r:(-(r.rounds-self.done[r.seed]),self.last.get(r.seed,-1),r.seed))
        model=ready[0].model
        candidates=[r for r in ready if r.model==model]
        if self.mode=="fifo":candidates.sort(key=lambda r:r.seed)
        if self.mode=="group":
            # Improve locality among otherwise equal-length requests.
            candidates.sort(key=lambda r:(-(r.rounds-self.done[r.seed]),r.quota,r.seed))
        clients=candidates[:self.capacity]
        if self.mode!="fifo":
            shift=(3*tick+1)%len(clients)
            clients=clients[shift:]+clients[:shift]
        return [r.seed for r in clients]

    def commit(self,seeds):
        if seeds!=self.admit() or len(set(seeds))!=len(seeds) or not seeds:
            raise ValueError("stale assignment")
        for seed in seeds:
            self.done[seed]+=1
            self.last[seed]=len(self.history)
        self.history.append(seeds[:])

    def restore(self,trace):
        for seeds in trace:self.commit(seeds)

    def complete(self):
        return all(self.done[k]==r.rounds for k,r in self.tasks.items())
