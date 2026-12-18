"""RF stages, December 18. All budgets count 20 ms actions on one shared batch."""
from __future__ import annotations

from collections import deque
import math
import random
from statistics import fmean

from robofidelity import six

SEEDS = six.SEEDS
MAIN = ("high", "low", "late256", "late128", "early256", "ramp", "adaptive")
# Entries are nominal high-action counts per 32 decisions, in four 128-update phases.
PROFILE = {
    "high": (32, 32, 32, 32), "low": (0, 0, 0, 0),
    "late256": (0, 0, 32, 32), "late128": (0, 0, 0, 32),
    "early256": (32, 32, 0, 0), "ramp": (8, 16, 24, 32),
    "adaptive": (8, 16, 24, 32),
    "early128": (32, 0, 0, 0), "uniform20": (20, 20, 20, 20),
    "reverse": (32, 24, 16, 8),
}
ORDER = ("late128", "early128", "late256", "early256", "adaptive", "ramp", "uniform20", "reverse")
PARENTS = {"late128": ("low",384), "early128": ("high",128),
           "late256": ("low",256), "early256": ("high",256),
           "ramp": ("periodic",128), "reverse": ("high",128)}
REUSE = ("high","low","periodic","event","random","learning")
BLOCK=32
GROUP=8


def scheduled(arm, updates=512):
    """Budget through completed updates. Adaptive is exact at 8-update boundaries."""
    if not 0<=updates<=512 or (arm=="adaptive" and updates%GROUP):
        raise ValueError("not an exact budget boundary")
    return sum(min(128,max(0,updates-128*i))*k for i,k in enumerate(PROFILE[arm]))


def expected_steps(arm, updates=512):
    return 512*50*(32*updates+scheduled(arm,updates))


def periodic(k):
    # Equally spaced including the first tick. Matches the older 8/32 reference.
    return [j for j in range(BLOCK) if (j*k+31)//32 != ((j+1)*k+31)//32]


class Scheduler:
    def __init__(self,arm,cohort=0):
        self.arm=arm
        self.cohort=cohort
        self.history=deque(maxlen=128)
        self.index=self.fine=0
        self.blocks=[]

    def _begin(self,u):
        k=PROFILE[self.arm][u//128]
        adaptive=self.arm=="adaptive" and k<32
        if not u%GROUP:
            self.credit=k*GROUP
        left=GROUP-u%GROUP
        self.k=k
        if adaptive:
            # Reallocate within this group only. Prior completed updates only.
            prev=[fmean(b["risk"]) for b in self.blocks[-9:]]
            delta=0
            if len(prev)>=2:
                ref=max(fmean(prev[:-1]),1.e-15)
                delta=max(-4,min(4,round(8*(prev[-1]/ref-1))))
            least=max(k-4,self.credit-(left-1)*(k+4))
            most=min(k+4,self.credit-(left-1)*(k-4))
            self.k=max(least,min(most,round(self.credit/left)+delta))
        self.credit-=self.k
        if self.credit<0 or (left==1 and self.credit!=0):
            raise ValueError("budget debt")
        self.fixed=set(periodic(self.k))
        self.active=adaptive
        self.ties=random.Random(6028000+100000*self.cohort+u)
        self.blocks.append(dict(fine=[],risk=[],forced=[],quota=self.k,unspent=self.credit))

    def take(self,risk=None):
        u,j=divmod(self.index,32)
        if not j:
            self._begin(u)
        row=self.blocks[-1]
        if self.active:
            if risk is None or not math.isfinite(risk) or risk<0:
                raise ValueError("invalid score")
            # Spread the integer quota over four 8-action intervals.
            group=j//8
            if j%8==0:
                self.need=((group+1)*self.k)//4-(group*self.k)//4
            left=8-j%8
            point=(risk,self.ties.random())
            force=self.need==left
            larger=sum(v>point for v in self.history)
            take=self.need>0 and (force or not self.history or larger*left<self.need*len(self.history))
            row["risk"].append(risk)
            if force:
                row["forced"].append(j)
            self.history.append(point)
            self.need-=int(take)
        else:
            take=j in self.fixed
        if take:
            row["fine"].append(j)
            self.fine+=1
        self.index+=1
        if j==31 and (len(row["fine"])!=self.k or
                      ((u+1)%GROUP==0 and self.fine!=scheduled(self.arm,u+1))):
            raise ValueError("invalid completed block")
        return take

    @property
    def world_steps(self):
        return 50*(self.index+self.fine)


class Risk(six.Risk):
    """Reuse the pre-action, TD-drift-weighted trace; no score needed in phase four."""
    def __init__(self,arm,cal):
        super().__init__("learning" if arm=="adaptive" else "high",cal)
        self.decisions=0

    def observe(self,*args):
        if self.decisions<384*32:
            super().observe(*args)

    def read(self,width):
        self.decisions+=1
        return super().read(width) if self.decisions<=384*32 else None


calibration=six.calibration
