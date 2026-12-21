"""GPU jobs for the native two-rate Go2 engine, distinct seeds for all stages."""
from robofidelity.impact_specs import job

PATHS=("oldserial","olddual","native_s","native","common","wave","double")
PILOTS=("olddual","native","common","wave","double")


def spec(arm,seeds,updates,mode,kernel="roundjt",reuse=True):
    assert mode in PATHS
    if mode.startswith("old"):return job(arm,seeds,updates,mode,kernel)
    r=job(arm,seeds,updates,"zip",kernel,reuse)
    r.update(executor=mode,route={"common":"pack","native_s":"two"}.get(mode,"dual"))
    return r


def pilot():
    return {"pilot-"+k:spec("L_fast",range(1010101,1010109),2,k) for k in PILOTS}
