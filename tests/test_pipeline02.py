import unittest
from tools import rf_pipeline02 as module


class PipelineTest(unittest.TestCase):
    def test_memory_guard(self):
        g=1024**3
        self.assertTrue(module.host_budget(49*g,55*g,11*g,120*g)["enough"])
        self.assertFalse(module.host_budget(49*g,66*g,10*g,120*g)["enough"])
        with self.assertRaises(ValueError):
            module.host_budget(49*g,20*g,21*g,120*g)

    def test_anchor_and_signal_in_opposite_order(self):
        jobs=module.design({"v3":"a","signal":"b"})
        self.assertEqual(list(jobs),["v3-serial","v3-overlap","signal-overlap","signal-serial","report"])
        for j in list(jobs.values())[:-1]:
            self.assertEqual(j["points"],[448,512])
            self.assertEqual(j["python"],"py40")

    def test_full_evidence_only(self):
        rows=[dict(seed=i,panel=k,update=512,hashes=dict.fromkeys(module.FIELDS,"same"))
              for i in range(24) for k in ("now","lag30","straight")]
        self.assertEqual(module.compare(rows,list(reversed(rows)))["matched"],72)
        copy=[dict(row,hashes=row["hashes"].copy()) for row in rows]
        copy[26]["hashes"]["ctrl"]="changed"
        z=module.compare(rows,copy)
        self.assertEqual(z["matched"],71)
        self.assertEqual(z["first"]["channels"],["ctrl"])
        with self.assertRaises(ValueError):
            module.compare(rows,copy[:-1])
        with self.assertRaises(ValueError):
            module.compare(rows,copy[:-1]+copy[:1])

    def test_single_materialization(self):
        # No compiled dependency is needed for the memory guard test.
        from unittest.mock import patch
        class Fake:
            device=type("Place",(),dict(type="cpu"))()
            shape=(9,10)
            dtype="f4"
            def numel(self):return 90
            def element_size(self):return 4
            def detach(self):return self
            def cpu(self):return self
        a=Fake()
        data=({"v":a},{"x":a},a,a,[1.],3.)
        def fake_mem(f):
            return {"memory.max":str(120*1024**3),"memory.current":str(15*1024**3),
                    "memory.stat":"inactive_file 0"}[f.name]
        with patch.object(module.Path,"read_text",fake_mem):
            x,b=module.snapshot(data)
            self.assertEqual(x,data)
            self.assertEqual(b["bytes"],4*90*4)
        with patch.object(module.Path,"read_text",fake_mem),patch.object(module,"host_budget",return_value={"enough":False}):
            self.assertIsNone(module.snapshot(data)[0])
