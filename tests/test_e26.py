from pathlib import Path
from unittest.mock import patch
import unittest
from tools import rf_e26 as w


class Judge(unittest.TestCase):
    def test_overlap_and_threshold(self):
        def data(a,b):
            times=dict(serial=(100,100),workers=a,captured=b)
            return {f"judge-{i+1}-{mode}":dict(process_s=t,matched=72)
                    for mode,seq in times.items() for i,t in enumerate(seq)}
        self.assertEqual(w.select(data((95,80),(100,75)))[0],"serial")
        self.assertEqual(w.select(data((92,80),(92,68)))[0],"captured")
        broken=data((70,60),(80,70))
        broken["judge-2-workers"]["matched"]=71
        with self.assertRaises(ValueError):
            w.select(broken)

    def test_balanced(self):
        with patch.object(w,"sha",return_value="fixture"):
            rows=w.jobs(Path("."))
        self.assertEqual(len(rows),7)
        self.assertEqual(list(rows["select"]["needs"]),list(rows)[:-1])
        tests=[[v["mode"] for v in rows.values() if v.get("block")==b] for b in (1,2)]
        self.assertEqual(tests[0],tests[1][::-1])
        self.assertEqual(set(tests[0]),set(w.MODES))
        for k,v in rows.items():
            if k!="select":
                self.assertEqual(v["python"],"py40")
                self.assertIn(v["step"],(448,512))
