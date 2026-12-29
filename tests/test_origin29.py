from pathlib import Path
from unittest.mock import patch
import tempfile
import unittest
from tools import rf_origin29 as o, rf_interleave29 as w


class Probe(unittest.TestCase):
    def test_source_digest_of_imported_module(self):
        self.assertEqual(o.module_digest(o),o.sha(Path(o.__file__)))

    def test_recovery_plan_validates_all_original_failures(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(o.d.dev.full,"jobs"):
            d=Path(temp)/"detail29"
            old=Path(temp)/"origin29"
            o.write(old/"plan.json",{})
            for path in (old/"lanes-complete.json",d/"repo/data/review29/origin29.json"):
                o.write(path,dict(plan=o.sha(old/"plan.json")))
            for root in (d,Path(temp)/"dense27"):
                for p in ("robofidelity/rf_train.py","scripts/p08/v3_order.py","scripts/p08/v3_reduce.py"):
                    o.write(root/"repo"/p,{})
            (old/"logs").mkdir()
            for k,j in o.design().items():
                if j["kind"]=="probe":
                    f=old/f"logs/{k}.log"
                    f.write_text("AttributeError: 'str' object has no attribute 'read_bytes'")
            self.assertEqual(o.jobs(d),o.design())
            f.write_text("unrelated")
            with self.assertRaises(ValueError):
                o.jobs(d)

    def test_factorial(self):
        d=o.design()
        self.assertEqual(set(o.CASES),{format(k,"03b")for k in range(8)})
        for k in o.CASES:
            left,right=d["pair-"+k]["needs"]
            self.assertEqual(dict(d[left],rep=2),d[right])
        self.assertEqual(len(d),25)

    def test_return_on_failed_short_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            a,b=Path(tmp)/"origin29",Path(tmp)/"rescue29"
            for d in (a,b):
                o.write(d/"plan.json",dict(gpu_after=["same"]))
                o.write(d/"registration.json",dict(plan=o.sha(d/"plan.json"),jobs={"train":dict(kind="train")}))
            (b/"status.md").touch()
            def refresh(_):
                import os
                s=(b/"status.md").stat().st_mtime_ns+1000000000
                os.utime(b/"status.md",ns=(s,s))
            with patch.object(w.time,"sleep",refresh),patch.object(w.subprocess,"run",side_effect=RuntimeError("interrupted")):
                with self.assertRaisesRegex(RuntimeError,"interrupted"):
                    w.run(a)
            self.assertFalse((b/"PAUSE").exists())
            o.write(b/"state/train.json",dict(state="running"))
            with self.assertRaisesRegex(RuntimeError,"delivery"):
                w.run(a)
            self.assertFalse((b/"PAUSE").exists())
