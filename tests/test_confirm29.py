from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from tools import rf_confirm29 as c


class Check(unittest.TestCase):
    def test_flags_and_coverage(self):
        p=c.design()
        self.assertEqual(len(p),72)
        self.assertEqual(c.ARMS["legacy"],("111",0))
        self.assertEqual(c.ARMS["restored"],("111",2))
        self.assertEqual(c.ARMS["rowcone"],("110",2))
        ids=set()
        for k,v in p.items():
            self.assertTrue(set(v.get("needs",[])+v.get("after",[]))<=ids)
            ids.add(k)
        for k in c.ARMS:
            self.assertEqual(p[k]["updates"],512)
            self.assertIn("gate-"+k,p[k]["needs"])
            self.assertEqual(len(p[k+"-report"]["needs"]),9)
            self.assertEqual(p[k]["python"],"py40")
            for i in (1,2):
                self.assertIn("allow-"+k,p[f"p{i}-{k}"]["needs"])
        self.assertEqual(c.DETAIL,c.read(c.ROOT/"data/review29/detail29.json")["plan"])

    def test_gate_keeps_missing_conditions_separate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            c.write(root/"detail29/plan.json",{})
            h=c.sha(root/"detail29/plan.json")
            c.write(root/"detail29/lanes-complete.json",dict(plan=h,states={"pair-111":"done","pair-110":"failed"}))
            with patch.object(c,"DETAIL",h),patch.object(c.drift,"receipt",return_value={"stable":True}):
                c.write(root/"detail29/receipts/pair-111.json",{})
                self.assertTrue(c.allow(root/"confirm29","legacy")["eligible"])
                self.assertTrue(c.allow(root/"confirm29","restored")["eligible"])
                self.assertFalse(c.allow(root/"confirm29","rowcone")["eligible"])

    def test_registration(self):
        cfg=c.read(c.ROOT/"config/acceleration.json")["current"]["execution_20261229"]
        data=c.read(c.ROOT/"data/review29/confirm29.json")
        self.assertIn("confirm29",cfg["gpu_order"])
        self.assertEqual(data["order"],list(c.design()))
        self.assertEqual(data["jobs"],c.design())
        self.assertEqual(data["gpu_after"][2],c.read(c.ROOT/"data/review29/rank29.json")["plan"])
        self.assertIsNone(data["deadline"])
