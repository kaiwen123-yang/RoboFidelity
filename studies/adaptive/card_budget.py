"""One-card planning arithmetic. No connection, submission, training or timing.
An observed full wave can be supplied as seconds via --wave-seconds.
"""
from math import ceil
import argparse,json
def estimate(tasks=3,methods=5,seeds=6,rounds=512,lanes=4,rate=15506,window=24,wave_seconds=None):
    n=tasks*methods*seeds
    actions=n*rounds*512*32
    # For a fair timing arm, do not mix arms or morphologies in one homogeneous wave.
    waves=tasks*methods*ceil(seeds/lanes)
    full=rounds*512*32*lanes
    seconds=waves*(wave_seconds if wave_seconds is not None else full/rate)
    billed=waves*full
    return dict(tasks=tasks,methods=methods,seeds=seeds,rounds=rounds,lanes=lanes,
        active_policies=n,active_decisions=actions,full_wave_equivalents=waves,
        capacity_decisions=billed,useful_fraction=actions/billed,
        min_useful_rate=actions/(window*3600),required_full_rate_if_padded=billed/(window*3600),
        ideal_hours=actions/rate/3600,full_wave_hours=seconds/3600,
        training_window_hours=window,within_training_window=seconds<=window*3600)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name,val in [('tasks',3),('methods',5),('seeds',6),('rounds',512),('lanes',4)]:
        p.add_argument('--'+name,type=int,default=val)
    p.add_argument('--window',type=float,default=24)
    p.add_argument('--rate',type=float,default=15506)
    p.add_argument('--wave-seconds',type=float)
    u=vars(p.parse_args())
    if any(v is not None and v<=0 for v in u.values()):p.error('values must be positive')
    print(json.dumps(estimate(**u),indent=2))
