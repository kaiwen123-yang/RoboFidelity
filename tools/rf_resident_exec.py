"""Optional split implementation for batches with counts known before the solve."""
import ctypes as ct
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"scripts"),str(ROOT/"tools")]
from tools import rf_blend_exec as native
from tools.rf_speed_trace import t,check
from robofidelity.resident22 import prefix


class Schedule(ct.Structure):
    _fields_=[("high",ct.c_int*9)]


def implementation(root,mode):
    check(mode in ("native","wave","double"),"independent streams required")
    parent=native.implementation(root,mode)
    class OwnerSplit(parent):
        def __init__(self,*args):
            super().__init__(*args)
            self.bound=None
            self.launch=self.io.lib.lanes_submit
            self.launch.argtypes=self.run.argtypes+[ct.POINTER(Schedule)]
            self.launch.restype=ct.c_int
            self.run=self.submit

        def bind_quotas(self,quotas):
            bounds=prefix(quotas)
            self.bound=Schedule((ct.c_int*9)(*bounds))
            self.known=bounds[-1]

        def submit(self,*args):
            check(self.bound is not None and args[-3]==self.known and self.io.bad.numel()>=2,
                  "physical slot binding")
            code=self.launch(*args,ct.byref(self.bound))
            if not code:t._assert_async(self.io.bad[1]==0,"low count")
            return code

        def execute(self,*args):
            check(self.bound is not None and self.hint is None,"explicit per-lane quotas required")
            return super().execute(*args)
    return OwnerSplit
