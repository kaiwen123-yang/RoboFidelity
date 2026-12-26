import tempfile
import unittest
from pathlib import Path

from tools import rf_ship26 as ship
from tools.rf_pool import write,sha


class Evidence(unittest.TestCase):
    def test_round_trip(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d).resolve()
            spec={"kind":"hybrid"}
            write(root/"plan.json",dict(jobs=dict(item=spec)))
            h=sha(root/"plan.json")
            write(root/"registration.json",dict(plan=h))
            write(root/"lanes-complete.json",dict(plan=h,states={"item":"negative"}))
            write(root/"receipts/item.json",dict(id="item",job=spec,plan=h,eligible=False,first=1))
            self.assertEqual(ship.validate(root)["states"]["item"],"negative")
            catalog=ship.catalog(root)
            z=ship.archive(root,catalog,root/"sample.zip")
            self.assertEqual(sha(z),sha(ship.archive(root,catalog,z)))
            write(root/"receipts/item.json",dict(id="item",job=spec,plan=h,eligible=True))
            with self.assertRaises(ValueError):
                ship.validate(root)
            with self.assertRaises(ValueError):
                ship.archive(root,ship.catalog(root),z)

    def test_log_filter(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d).resolve()
            write(root/"plan.json",dict(jobs=dict(item={})))
            (root/"logs").mkdir()
            (root/"logs/item.log").write_text("Authorization: Bearer [fake]",encoding="utf8")
            with self.assertRaises(ValueError):
                ship.catalog(root)
