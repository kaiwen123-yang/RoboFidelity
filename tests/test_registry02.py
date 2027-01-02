"""Cross-check the deployment graph without running the scheduler or reading training state."""
import copy
import json
from pathlib import Path
import unittest

from tools import rf_status26 as inspect, rf_eta02 as eta, rf_second02 as stage


ROOT=Path(__file__).resolve().parents[1]


class CurrentDeployment(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.current=inspect.read(ROOT/"config/acceleration.json")["current"]
        cls.known={}
        for suffix in ("26","27","28","29","30","02"):
            for path in (ROOT/"data"/("review"+suffix)).glob("*"+suffix+".json"):
                r=inspect.read(path)
                if "task_count" in r:
                    cls.known[path.stem]=r

    def test_unchanged_work_and_no_double_counting(self):
        prior=inspect.read(ROOT/"data/review02/superseded.json")
        self.assertTrue(prior["withdrawn"])
        changes=self.current["withdrawn_20270102"]
        self.assertEqual(set(changes),set(prior["registrations"]))
        names=inspect.round_names(self.current,self.known)
        self.assertEqual(set(changes.values())-{"recount02"},eta.CONDITIONAL)
        self.assertEqual(set(stage.CHAIN)|{"beval02"},eta.CONDITIONAL)
        self.assertEqual(stage.VERDICT,self.known["recount02"]["plan"])
        self.assertEqual(len(names),len(set(names)))
        self.assertFalse(set(names)&set(changes))
        for name,rec in prior["registrations"].items():
            self.assertEqual(rec["entries"]+rec["receipts"]+rec["compute_children"],0)
            older=self.known[name]
            newer=self.known[changes[name]]
            self.assertEqual(rec["replacement"],changes[name])
            self.assertEqual([rec["earlier"],rec["later"]],[older["plan"],newer["plan"]])
            self.assertEqual(older["module"],newer["module"])
            for field in ("order","jobs","cpu_capacity","task_count","deadline","wrappers","gpu_after"):
                expected=json.dumps(older[field])
                for k,v in changes.items():
                    expected=expected.replace(k,v).replace(self.known[k]["plan"],self.known[v]["plan"])
                self.assertEqual(json.loads(expected),newer[field],(name,field))

    def test_reject_mismatched_terminal_or_capacity(self):
        stamps=self.known.copy()
        stamps["recount02"]=copy.deepcopy(stamps["recount02"])
        stamps["recount02"]["jobs"]["read-roster02"]["hold"][2]="other"
        with self.assertRaisesRegex(ValueError,"unbound"):
            inspect.round_names(self.current,stamps)
        stamps=self.known.copy()
        stamps["dog02"]=dict(stamps["dog02"],cpu_capacity=40)
        with self.assertRaisesRegex(ValueError,"capacity"):
            inspect.round_names(self.current,stamps)

    def test_all_dependencies_precede_the_worker(self):
        for k in inspect.round_names(self.current,self.known):
            data=self.known[k]
            before=set()
            for key in data["order"]:
                job=data["jobs"][key]
                for dep in job.get("after",[])+job.get("needs",[]):
                    self.assertIn(dep,before,(k,key))
                before.add(key)
            self.assertEqual(data["task_count"],len(before))
