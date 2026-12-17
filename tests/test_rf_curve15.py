"""Read-only checks of 8015 identities, clocks and paired risk calculations."""
import json
import unittest

from tools import rf_curve_summary as summary


class CurveTest(unittest.TestCase):
    def test_exact_threshold_ties(self):
        height,up = summary.f32(.12),summary.f32(.36)
        self.assertEqual(summary.cause(height,up),0)
        self.assertEqual(summary.cause(height-.001,up),1)
        self.assertEqual(summary.cause(height,up-.001),2)
        self.assertEqual(summary.cause(height-.001,up-.001),3)

    def test_matched_worlds(self):
        a,b = [1,0,3,2]+[0]*380,[0,1,1,2]+[0]*380
        self.assertEqual(summary.compare(a,b),dict(neither=381,new=1,removed=1,both=1))
        with self.assertRaises(ValueError):
            summary.compare(a,b[:-1])

    def test_recompute(self):
        result = summary.build()
        self.assertEqual(result,summary.read(summary.ANALYSIS))
        self.assertEqual(len(result["rows"]),18)
        for n,paired in result["paired"].items():
            self.assertEqual(sum(paired.values()),384)
            self.assertEqual(result["rows"]["fixed-"+n]["fall"],paired["both"]+paired["new"])
            self.assertEqual(result["rows"]["stock-"+n]["fall"],paired["both"]+paired["removed"])

    def test_corrupted_record(self):
        summary_file = summary.read(summary.DIR/"summary.json")
        meta = next(x for x in summary.read(summary.curve.TABLE)["models"] if x["name"]=="fixed-512")
        row = summary.read(summary.DIR/"fixed-512.json")
        for mutate in (
            lambda r: r.update(update=1),
            lambda r: r["cases"]["first"].__setitem__(0,600),
            lambda r: r["cases"]["fall_cause"].__setitem__(0,0),
            lambda r: r["cases"]["reason"].pop(),
            lambda r: r["all384"].update(n=320),
            lambda r: r["fall_windows"]["1"].update(n=-1),
            lambda r: r["anchor"].update(first=-1),
        ):
            bad = json.loads(json.dumps(row))
            mutate(bad)
            with self.assertRaises(ValueError):
                summary.verify_row(bad,meta,summary_file["stop"],summary_file["restart"])


if __name__=="__main__":
    unittest.main()
