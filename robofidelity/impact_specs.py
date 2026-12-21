"""Fixed intervention and physics arms for the GPU workers."""
from robofidelity import cost_plan as directions

BURSTS=("L_draw","L_net4","L_evt4")
PILOTS=("serial","dual","auto","double","peers","deep","relay")


def job(arm,seeds,updates,mode,kernel,known=True):
    assert mode in ("oldserial","olddual","serial","zip","double","reverse","burst")
    route="two" if mode in ("oldserial","serial") else "dual"
    return dict(directions.spec(arm,seeds,updates,"dual",kernel,route),executor=mode,
                reuse=bool(known and not mode.startswith("old")))


def pilot():
    out={}
    for key in PILOTS:
        seeds=list(range(1002101,1002109))
        if key=="peers":seeds=[1002109,1002104,1002110,1002103,1002111,1002102,1002112,1002101]
        mode={"serial":"oldserial","dual":"olddual","double":"double","relay":"double"}.get(key,"zip")
        out["pilot-"+key]=job("L_fast",seeds,2,mode,key if key in ("deep","relay") else "roundjt")
    return out
