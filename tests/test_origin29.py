from pathlib import Path
from unittest.mock import patch
import tempfile
import unittest
from tools import rf_origin29 as o, rf_interleave29 as w


class Probe(unittest.TestCase):
    def test_source_digest_of_imported_module(self):
        self.assertEqual(o.module_digest(o),o.sha(Path(o.__file__)))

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
