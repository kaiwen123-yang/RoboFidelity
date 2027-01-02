"""Cross-check the public deployment registry against machine-readable registrations."""
import json
from pathlib import Path
import tempfile
import unittest
from tools.rf_status26 import inspect,read,sha,pending_inputs

ROOT=Path(__file__).resolve().parents[1]


class Registry(unittest.TestCase):
    def test_terminal_handoff_is_not_a_human_decision(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"batch").mkdir()
            gate = ["batch/lanes-complete.json#plan","==","digest"]
            p = dict(gpu_after=gate, tasks=[dict(id="one",lane="cpu",hold=gate),
                                         dict(id="two",lane="cpu",hold=["approval.json#permit","==",True]),dict(id="three",lane="gpu")])
            self.assertEqual(pending_inputs(root,p,{"two"}),{})
            self.assertEqual(pending_inputs(root,p,{"one"})["batch"]["status"],"pending")
            path = root/"batch/lanes-complete.json"
            path.write_text(json.dumps(dict(plan="unexpected")))
            self.assertEqual(pending_inputs(root,p,{"three"})["batch"]["status"],"mismatch")
            path.write_text(json.dumps(dict(plan="digest")))
            self.assertFalse(pending_inputs(root,p,{"one","three"}))

    def test_device_and_cpu_dependency_map(self):
        config=read(ROOT/"config/acceleration.json")["current"]
        waves=config["execution_20261227"]
        self.assertFalse(waves["formal"])
        self.assertEqual(waves["development_targets"],dict(go2=6,hand_spin=4))
        def reg(k):
            return read(ROOT/f"data/review{k[-2:]}/{k}.json")
        before="handshare26"
        for next_name in waves["gpu_order"]:
            self.assertEqual(reg(next_name)["gpu_after"],
                             [f"../{before}/lanes-complete.json#plan","==",reg(before)["plan"]])
            before=next_name
        for group in ("cpu_main_order", "gpu_order"):
            for name in ("AGENTS.md","docs/plan.md","docs/handoff.md","docs/d54-entry26.md"):
                self.assertIn(" → ".join(waves[group]),(ROOT/name).read_text(encoding="utf8"))
        cpu=waves["cpu_main_order"]
        for name in cpu:
            self.assertTrue(all(v.get("cpu") for v in reg(name)["jobs"].values()))
        for left, right in zip(cpu,cpu[1:]):
            self.assertIn([f"../{left}/lanes-complete.json#plan","==",reg(left)["plan"]],
                          [j.get("hold") for j in reg(right)["jobs"].values()])
        reports=reg(waves["reporter"])["jobs"]
        own=waves["own_report"]
        extra=waves["cpu_parallel"]
        for member,predecessor in extra.items():
            stage=reg(member)
            self.assertTrue(all(v.get("cpu") for v in stage["jobs"].values()))
            self.assertIn([f"../{predecessor}/lanes-complete.json#plan","==",reg(predecessor)["plan"]],
                          [j.get("hold") for j in stage["jobs"].values()])
        self.assertEqual(reg("transfer27")["cpu_capacity"],4)
        self.assertEqual(reg("horizon27")["cpu_capacity"],4)
        self.assertEqual(extra["horizon27"],"transfer27")
        follow=cpu[cpu.index(extra["transfer27"])+1:]
        self.assertLessEqual(max(reg(k)["cpu_capacity"] for k in follow)+reg("transfer27")["cpu_capacity"],16)
        self.assertEqual(extra["trigger27"],"transfer27")
        self.assertEqual(reg("trigger27")["cpu_capacity"],2)
        self.assertLessEqual(max(reg(k)["cpu_capacity"] for k in follow)+
                             sum(reg(k)["cpu_capacity"] for k,p in extra.items() if p=="transfer27"),18)
        all_names=set(waves["gpu_order"]+cpu+list(extra))
        self.assertEqual({v["source"] for v in reports.values()},all_names-set(own))
        self.assertTrue(set(own)<=all_names)
        for name,key in own.items():
            regdata=reg(name)
            self.assertTrue(regdata["jobs"][key]["cpu"])
            self.assertEqual(regdata["jobs"][key]["after"],regdata["order"][:-1])
            self.assertEqual(regdata["order"][-1],key)
        for x in reports.values():
            self.assertEqual(x["hold"][2],reg(x["source"])["plan"])

    def test_protocol(self):
        cfg=read(ROOT/"config/acceleration.json")["current"]
        text=(ROOT/"docs/registry26.md").read_text(encoding="utf8")
        for name in cfg["keep_queues"]:
            self.assertIn(name[-2:], ("26", "27", "28", "29", "30", "02"))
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
