"""Extract offline compiler resources. No GPU profiling or context attached."""
from pathlib import Path
import os
import re
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.rf_world_state import check,save,digest


def export(root):
    exe="/usr/local/cuda/bin/cuobjdump"
    records={}
    for name,stem in (("mvjt","_rf_line_mass__"),("roundjt","_rounded21_massforce__"),
                      ("deep","_rounded21_deep__"),("relay","_rounded21_relay__"),("readout","make__locals__jt_grad")):
        found=list((root.parent/"warp/1.20.0").glob(f"wp_{stem}*/*.sm120.cubin"))
        check(len(found)==1,"compiler identity "+name)
        cubin=found[0]
        lines=subprocess.check_output([exe,"-res-usage",str(cubin)],text=True).splitlines()
        pos=[i for i,x in enumerate(lines) if "cuda_kernel_forward:" in x]
        check(len(pos)==1,"function")
        pos=pos[0]
        stats={k:int(v) for k,v in re.findall(r"(REG|STACK|SHARED|LOCAL):(\d+)",lines[pos+1])}
        check(len(stats)==4,"resources")
        records[name]=dict(details=stats,sha=digest(cubin),cubin=cubin.name,entry=lines[pos].strip())
    save(root/"results/resources.json",dict(source=digest(__file__),records=records,tool=digest(exe),
         scope="Static sm120 compiler resources only. Not dynamic occupancy, spill traffic or GPU utilization."))


if __name__=="__main__":
    check(os.environ.get("CUDA_VISIBLE_DEVICES")=="-1","CPU only")
    export(Path(sys.argv[1]))
