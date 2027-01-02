import unittest
from tools import rf_scene02 as study


class CurrentReplay(unittest.TestCase):
    def test_same_robot_same_controller_same_start(self):
        ledger=study.read(study.ROOT/"data/review02/cross-cases.json")
        self.assertEqual(ledger["owners"]["cross02"]["plan"],study.PLAN)
        release=study.read(study.ROOT/"data/review02/confirmed-uploads.json")["cross02"]
        self.assertEqual(release["ledger"]["members"],study.MEMBERS)
        self.assertEqual(len(study.CASES),4)
        self.assertEqual(study.CASES[2][:3],study.CASES[3][:3])
        self.assertNotEqual(study.SEEDS[2],study.SEEDS[3])
        for (robot,panel,index,won),s in zip(study.CASES,study.SEEDS,strict=True):
            z=ledger["study"][robot]
            cases={**z["basics"],**z["per_identity"][str(s)]}
            where=ledger["panels"].index(panel)*48+index
            result=[bool(study.frames.decode(cases[name]["success"]) & (1<<where))
                    for name in study.METHODS[robot]]
            self.assertEqual(result,[won,not won])
        self.assertEqual(sum(study.video.LENGTH[r]+study.video.FREEZE for r,_,_,_ in study.CASES),510)
        self.assertEqual(study.DISPLAY["verified"],6*48)

    def test_necessary_does_not_mean_sufficient(self):
        self.assertEqual(study.status(.10,9,9,-1),"low_short")
        self.assertEqual(study.status(.10,30,2,-1),"low")
        self.assertEqual(study.status(.11,9,0,-1),"short")
        self.assertEqual(study.status(.11,11,9,-1),"other")
        self.assertEqual(study.status(.11,11,10,-1),"passed")
        for z in [(.09,30,10,-1),(.11,9,10,-1),(.11,12,10,40)]:
            with self.assertRaises(ValueError):
                study.status(*z)
