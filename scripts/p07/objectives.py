"""No evaluation-only channel goes to the policy. Matching 500 Hz stop windows."""
import torch
from p06.support import ForceTrace

class Trace(ForceTrace):
    def __init__(self, sim):
        super().__init__(sim)
        self.xy=torch.empty((10,sim.n,2),device=sim.v.device)
    def capture_launch(self,graph):
        super().capture_launch(graph)
        self.xy[(self.i-1)%10].copy_(self.sim.v[:,:2])

class Rewards:
    def __init__(self,n,device):
        self.held=torch.zeros(n,device=device,dtype=torch.int32)
        self.lookback=torch.arange(10,0,-1,device=device,dtype=torch.int32)[:,None]

    def reset(self,mask):
        self.held[mask]=0
    def compute(self,stopped,xy,swap,terminal):
        # xy contains the ten feedback endpoints since the last policy action.
        # One out-of-bound sample restarts the 101-point uninterrupted run.
        speed2=(xy*xy).sum(-1)
        low=speed2 <= .05**2
        # Count low-speed endpoints *after* the last fast sample of this action.
        seen=torch.where(low,11,self.lookback).amin(0)
        run=torch.where(seen==11,self.held+10,seen-1)
        self.held.copy_(torch.where(stopped,run.clamp(max=101),0))
        locked=self.held==101
        # Both duration and instantaneous speed use only the realized prefix.
        stationary=(.35*torch.exp(-160*speed2.mean(0))+.50*locked.float())*stopped
        event=1.6*swap*(~stopped)
        return (stationary+event)*(~terminal),locked

def curvature(actor,obs,ids,done,worlds,scale):
    """Second difference on three deterministic policy targets within one episode.
    No filtering during inference, no path across resets or rollout boundaries.
    The stochastic log likelihood still uses the original proposal.
    """
    b=(ids-worlds).clamp(min=0)
    a=(ids-2*worlds).clamp(min=0)
    valid=(ids>=2*worlds)&(~done[a])&(~done[b])
    u,v,w=actor(torch.cat([obs[a],obs[b],obs[ids]])).tanh().chunk(3)
    sq=((w-2*v+u)*scale).square().sum(1)
    return (sq*valid).sum()/valid.sum().clamp(min=1)
