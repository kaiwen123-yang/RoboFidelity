"""Training-only supervision from 500 Hz measured forces. No contact data in policy input."""
import numpy as np
import torch
from p03.e11_signal import TH
class ForceTrace:
    def __init__(self,sim):
        from p02x.gpu import wp,mj,XML,LEGS,support,contact_sum,ET
        self.sim=sim;self.wp=wp;self.i=0
        tree=ET.parse(XML).getroot();tree.remove(tree.find('sensor'))
        model=mj.MjModel.from_xml_string(ET.tostring(tree,encoding='unicode'))
        self.feet=wp.array([model.geom(k).id for k in LEGS],dtype=int)
        self.ids=wp.array(np.arange(sim.data.naconmax,dtype=np.int32),dtype=int)
        self.six=wp.zeros(sim.data.naconmax,dtype=wp.spatial_vector)
        self.f=wp.zeros((sim.n,4),dtype=float);self.ft=wp.to_torch(self.f)
        self.tr=torch.zeros((10,sim.n,4),device='cuda')
        self.support=support;self.total=contact_sum
    def capture_launch(self,graph):
        self.wp.capture_launch(graph)
        self.f.zero_();d=self.sim.data
        self.support.contact_force(self.sim.model,d,self.ids,True,self.six)
        self.wp.launch(self.total,dim=d.naconmax,inputs=[d.contact.geom,d.contact.worldid,d.nacon,self.feet,self.six,self.f])
        self.tr[self.i%10].copy_(self.ft);self.i+=1
    def __getattr__(self,x):return getattr(self.wp,x)
class Evidence:
    def __init__(self,n,device):
        self.hist=torch.zeros((11,n,4),device=device)
        self.last=torch.zeros(n,dtype=torch.int64,device=device)
    def reset(self,ids):
        self.hist[:,ids]=0;self.last[ids]=0
    def read(self,trace,moving):
        # Endpoint support on both feet for 21 samples. Last 10 samples also need
        # three consecutive readings below 1 N on both contralateral feet.
        z=torch.cat((self.hist,trace),0)
        self.hist.copy_(z[-11:])
        left=z[:,:,[0,1]];right=z[:,:,[3,2]]
        sustained=(torch.minimum(left,right)>=TH).all(0)
        low=(torch.maximum(left[-10:],right[-10:])<1.).flip(2)
        lifted=(low[:-2]&low[1:-1]&low[2:]).any(0)
        support=sustained&lifted
        sign=support[:,0].long()-support[:,1].long()
        exchange=(sign*self.last==-1)&moving
        self.last.copy_(torch.where(moving,torch.where(sign==0,self.last,sign),0))
        # Bounded dense shaping at walking commands, no reward for unloading while standing.
        lo=torch.minimum(left[-10:],right[-10:]).clamp_min(0.).mean(0)
        hi=torch.maximum(left[-10:],right[-10:]).clamp_min(0.).mean(0).flip(1)
        quality=(lo.div(TH).clamp_max(1.)*torch.exp(-hi/14.)).amax(1)
        targets=torch.cat([torch.log1p(trace.clamp(0.,450.).mean(0))/5.,sustained.float()],1)
        return targets,quality*moving,exchange.float(),(support.any(1)&moving).float()
