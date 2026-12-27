"""Cross-check the public deployment registry against machine-readable registrations."""
import json
from pathlib import Path
import tempfile
import unittest
from tools.rf_status26 import inspect,read,sha

ROOT=Path(__file__).resolve().parents[1]


class Registry(unittest.TestCase):
    def test_protocol(self):
        cfg=read(ROOT/"config/acceleration.json")["current"]
        text=(ROOT/"docs/registry26.md").read_text(encoding="utf8")
        for name in cfg["keep_queues"]:
            self.assertIn(name[-2:], ("26", "27"))
            reg=read(ROOT/f"data/review{name[-2:]}/{name}.json")
            self.assertIn(name,text)
            self.assertTrue((ROOT/cfg["registered"][name]["source"]).exists())
            self.assertIn(reg["source"][:7],text)
            self.assertIn(reg["plan"][:12],text)
            self.assertIsNone(reg["deadline"])
            self.assertEqual(reg["task_count"],len(reg["order"]))
            self.assertEqual(set(reg["jobs"]),set(reg["order"]))
            earlier=set()
            for k in reg["order"]:
                self.assertTrue(set(reg["jobs"][k].get("needs",[]))<=earlier)
                earlier.add(k)
        for file in ("AGENTS.md","README.md","docs/plan.md","docs/handoff.md","docs/validation.md"):
            self.assertIn("registry26.md",(ROOT/file).read_text(encoding="utf8"))

    def test_rejected_receipt(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            def save(file,x):
                path=root/file
                path.parent.mkdir(exist_ok=True,parents=True)
                path.write_text(json.dumps(x),encoding="utf8")
            job={"kind":"sample"}
            plan=dict(source="abc",jobs=dict(sample=job),tasks=[dict(id="sample",done="result.json")],
                      deadline=None,gpu_after=["prior.json#plan","==","ready"])
            save("plan.json",plan)
            reg=dict(plan=sha(root/"plan.json"),source="abc",order=["sample"],jobs=plan["jobs"])
            save("registration.json",reg)
            self.assertEqual(inspect(root,reg)["counts"],{"waiting":1})
            save("state/sample.json",dict(state="done"))
            save("result.json",dict(id="sample",plan="changed",job=job,eligible=True))
            with self.assertRaises(ValueError):
                inspect(root,reg)
