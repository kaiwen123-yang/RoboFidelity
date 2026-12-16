"""Audit the frozen eight-update records offline. No access to D57 or GPUs.
This compares recorded digest fields, not downloaded/recomputed model tensors.
"""
from pathlib import Path
import json, math

DATA=Path(__file__).resolve().parents[2]/'results/terrain_memory/p08/v3_paper/audit.json'
LABELS=['native','fixed',*'ABCDEF']

def require(x,msg):
    if not x:raise ValueError(msg)

def check(raw):
    totals=raw['totals']
    runs=raw['records']
    seeds=list(map(str,range(8111,8135)))
    require(set(totals)==set(runs)==set(LABELS),'layout set')
    for k in LABELS:
        z=totals[k]
        workers,lanes=z['workers'],z['lanes']
        require(set(runs[k])==set(seeds) and z['clean'] and z['policies']==48
                and z['waves']*workers*lanes==48 and z['worlds']==workers*lanes*512,'occupancy '+k)
        require(z['actions']==48*8*16384,'work '+k)
        require(math.isclose(z['actions']/z['wall_s'],z['inclusive_rate'],rel_tol=1e-10),'wall '+k)
        require(math.isclose(48*7*16384/z['steady_s'],z['steady_rate'],rel_tol=1e-10),'steady '+k)
        require(len(z['per_wave'])==z['waves'] and math.isclose(
            z['waves']/sum(1/v for v in z['per_wave']),z['steady_rate'],rel_tol=1e-10),'waves '+k)
        places={}
        for seed,pair in runs[k].items():
            require(len(pair)==2,'unmatched '+seed)
            for row in pair:
                b,r,l=[row[x]for x in ('wave','rank','lane')]
                require(0<=b<z['waves'] and 0<=r<workers and 0<=l<lanes and
                        (b,r,l) not in places,'colliding lane')
                places[b,r,l]=int(seed)
                for key in ('actor','state','log','initial','schedule'):
                    require(len(bytes.fromhex(row[key]))==32,'digest '+key)
        for seed,pair in runs[k].items():
            for row in pair:
                other=[places[row['wave'],row['rank'],i] for i in range(lanes) if i!=row['lane']]
                require(other==row['peers'] and int(seed) not in other,'peer identity')
    originals=0
    distinct=set()
    for s in seeds:
        group=[v for k in LABELS[1:] for v in runs[k][s]]
        origin=runs['native'][s]
        npeer=len({tuple(z['peers'])for z in group})
        require(len(group)==14 and npeer==5,'exposure')
        for field in ('actor','state','log'):
            require(len({z[field]for z in group})==1,s+' diverged in '+field)
        for field in ('initial','schedule'):
            require(len({z[field]for z in group+origin})==1,s+' setup '+field)
        distinct.add(group[0]['state'])
        require(origin[0]['actor']!=group[0]['actor'],'stock-to-ordered claim')
        originals+=int(origin[0]['actor']!=origin[1]['actor'])
    require(originals==len(distinct)==24,'original baseline or independent seeds')
    pre=totals['native'];f=totals['F']
    return dict(original_actor_mismatches=originals,ordered_seeds=len(seeds),ordered_records=len(seeds)*14,
        peer_lists_per_seed_including_solo=5,steady_gain=f['steady_rate']/pre['steady_rate'],
        inclusive_gain=f['inclusive_rate']/pre['inclusive_rate'],saved_percent=100*(1-f['wall_s']/pre['wall_s']),
        same_16_policies_E_over_D=totals['E']['steady_rate']/totals['D']['steady_rate'],
        F_over_E=f['steady_rate']/totals['E']['steady_rate'])

if __name__=='__main__':print(json.dumps(check(json.loads(DATA.read_bytes())),indent=2))
