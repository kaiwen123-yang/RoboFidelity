import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import unittest
import xml.etree.ElementTree as ET
from tools import rf_platform26 as p
from tools import rf_hand26 as hand

ROOT=Path(__file__).resolve().parents[1]


class Platform(unittest.TestCase):
    def test_design_without_simulation_dependencies(self):
        subprocess.run([sys.executable, "-B", "-S", "-c",
                        "from tools import rf_platform26 as p; assert len(p.jobs(None)) == 82"],
                       cwd=ROOT, check=True)

    def test_fixture(self):
        info=json.loads((hand.OUTPUT/"manifest.json").read_bytes())
        self.assertEqual(info["revision"],hand.REV)
        for k,meta in info["files"].items():
            self.assertEqual(hashlib.sha256((hand.OUTPUT/k).read_bytes()).hexdigest(),meta["local"])
        for k in hand.XML:
            tree=ET.parse(hand.OUTPUT/k)
            self.assertFalse(tree.findall(".//mesh"))
            self.assertFalse(tree.findall(".//geom[@mesh]"))
        hand_xml=ET.parse(hand.OUTPUT/"leap_rh_mjx.xml")
        self.assertEqual(len(hand_xml.findall(".//contact/exclude")),30)
        self.assertEqual(len(hand_xml.findall(".//actuator/position")),16)
        self.assertEqual(len([x for x in hand_xml.findall(".//geom") if x.get("class") in ("tip","thumb_tip")]),4)
        cube=ET.parse(hand.OUTPUT/"reorientation_cube.xml")
        self.assertEqual(cube.find(".//geom[@name='cube']").get("mass"),".108")

    def test_active_mesh_rejected(self):
        with self.assertRaises(AssertionError):
            hand.reduce_xml(b'<mujoco><worldbody><geom mesh="active" type="mesh"/></worldbody></mujoco>')

    def test_design(self):
        rows=p.jobs(ROOT)
        self.assertEqual(len(rows),82)
        self.assertTrue(all(j["cpu"] for j in rows.values()))
        self.assertEqual(len([r for r in rows.values() if r["kind"]=="hold"]),18)
        for robot in p.AGENTS:
            for ms in (1,2):
                q=[r for r in rows.values() if r["kind"]=="ppo" and r["robot"]==robot and r["ms"]==ms]
                self.assertEqual([r["seed"] for r in q],list(p.SEEDS))
                self.assertTrue(all(r["points"]==[64,256,448,512] for r in q))
                self.assertTrue(all(not set(r["panels"])&{2658103,2658104,2658199} for r in q))
                self.assertEqual(len(q[0]["needs"]),2 if robot=="g1" else 0)

    @unittest.skipUnless(importlib.util.find_spec("mujoco"),"native MuJoCo")
    def test_model(self):
        from robofidelity.platform26 import hand_model
        m=hand_model(1.)
        self.assertEqual((m.nq,m.nv,m.nu,m.nmesh),(23,22,16,0))
        self.assertEqual(m.opt.iterations,50)
