"""Check archived comparisons and the split between repair success and science."""
import json
from pathlib import Path
import unittest


ROOT=Path(__file__).resolve().parents[1]


class Archived(unittest.TestCase):
    def test_ledger(self):
        import hashlib
        data=json.loads((ROOT/'data/review29/ordering-evidence.json').read_bytes())
        self.assertIsNone(data['formal_speedup'])
        for name,entry in data['inputs'].items():
            reg=ROOT/f'data/review29/{name}.json'
            self.assertEqual(entry['registration_sha256'],hashlib.sha256(reg.read_bytes()).hexdigest())
            self.assertEqual(entry['plan'],json.loads(reg.read_bytes())['plan'])
        self.assertFalse(data['repairs']['stack28']['complete'])
        self.assertEqual({k:len(v['observed']) for k,v in data['repairs'].items()},
                         {'stack28':1,'route28':4,'layout28':5})
        self.assertEqual(len(data['workspace_failures']),10)
        self.assertEqual(data['micro']['base24']['first']['constraint_force'],1)
        self.assertEqual(data['micro']['base24']['first']['free_acc'],2)
        self.assertTrue(data['micro']['check42']['stable'])

    def test_factors(self):
        data=json.loads((ROOT/'data/review29/ordering-evidence.json').read_bytes())
        self.assertTrue(data['matched_initial_control_rng'])
        self.assertEqual(len(data['cells']),8)
        for key,cell in data['cells'].items():
            for counts in cell['hooks']:
                self.assertEqual(''.join(str(int(counts[k]>0)) for k in ('order','cone','grad')),key)
            delta=cell['difference']
            self.assertEqual(cell['stable'],not (delta['changed_ticks'] or delta['tensors'] or delta['updated']))
            self.assertEqual(delta['updated'],cell['post'][0]!=cell['post'][1])
        self.assertEqual({k for k,x in data['cells'].items() if x['stable']},{'110','111'})
        self.assertTrue(all(data['invariant_across_110_111'].values()))
