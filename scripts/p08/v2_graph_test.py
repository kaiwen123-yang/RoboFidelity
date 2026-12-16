"""Opt-in policy-only regression; the default mode never opens the GPU.
Run with PYTHONPATH=scripts python -B -m p08.v2_graph_test [--cuda].
For CUDA tests the first comparison uses eager p07 against captured P08.
The second uses captured p07 against eager P08 with identical synthetic data.
Both check full optimizer state and explicit independent RNG outputs.
"""
import argparse
from contextlib import nullcontext
import json
import os
from unittest.mock import patch


def test(cuda=False, qualification=False):
    if not cuda:
        os.environ['CUDA_VISIBLE_DEVICES']=''
    import torch
    from p07 import gait
    from p08 import fast_vector,fast_vector_test,v2_graph
    torch.set_num_threads(1)
    old_train=gait.train
    old_lane=fast_vector._lane
    results={}
    stream=torch.cuda.stream(torch.cuda.Stream()) if cuda else nullcontext()
    with stream:
        for name,mod,key,old in [('vector',gait,'train',old_train),('single',fast_vector,'_lane',old_lane)]:
            with v2_graph.enabled(cpu_fixture=not cuda) as report:
                # Keep the other side completely eager to catch common faults.
                with patch.object(mod,key,old):
                    fast_vector_test.test(use_cuda=cuda,qualification=qualification)
            if cuda:
                torch.cuda.synchronize()
            stats=report.stats()
            lanes=stats['lanes']
            assert len(lanes)==(6 if name=='vector' else 2)
            assert sorted(i['updates'] for i in lanes)==([2,2,2,2,8,8] if name=='vector' else [8,8])
            assert stats['optimizer_steps']==(768 if name=='vector' else 512)
            assert stats['capture_count']==(len(lanes) if cuda else 0)
            assert stats['replays']==(stats['optimizer_steps']-4*len(lanes) if cuda else 0)
            assert old_train is gait.train and old_lane is fast_vector._lane
            results[name]=stats
    return dict(device='cuda' if cuda else 'cpu',comparisons=results,
                scope='Synthetic states and forces. No MJWarp or robot execution.')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--cuda',action='store_true')
    opt=parser.parse_args()
    print(json.dumps(test(opt.cuda),allow_nan=False))
