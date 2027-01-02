import unittest
from tools import rf_fixed02 as controls


class FixedControls(unittest.TestCase):
    def test_fair_work(self):
        for b in (1,2):
            jobs=controls.design(b,"abc")
            order=[k for k,v in jobs.items() if v["kind"]=="train"]
            self.assertEqual(order,list(controls.ARMS if b==1 else controls.ARMS[::-1]))
            self.assertEqual(len(jobs),67)
            for key in controls.ARMS:
                self.assertEqual(jobs[key]["python"],"py40" if key=="rowcone" else "py42")
                self.assertEqual(jobs[key]["seeds"],list(controls.exp.control.NEW[b]))
                self.assertEqual(jobs[key]["updates"],512)
                self.assertEqual(jobs[key+"-report"]["needs"],[key]+[f"{key}-u{u}" for u in controls.exp.STEPS])
                self.assertEqual(jobs["gate-"+key]["needs"],["p1-"+key,"p2-"+key])
                self.assertEqual(jobs["p1-"+key]["updates"],12)
                self.assertEqual(jobs["p2-"+key]["updates"],12)
                for u in controls.exp.STEPS:
                    self.assertEqual(jobs[f"{key}-u{u}"]["python"],"py40")
                    self.assertEqual(jobs[f"{key}-u{u}"]["cohort"],b)
