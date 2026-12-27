import json
from pathlib import Path
import tempfile
import unittest
import zipfile

from tools import rf_restore27 as restore


class Restore(unittest.TestCase):
    def test_index(self):
        d = restore.read(restore.HERE/"supplement.json")
        records = restore.read(restore.HERE/"pilots.json")
        items = records["objects"]
        self.assertEqual(len(items), 870)
        self.assertEqual(len({k for row in items.values() for k in row["paths"]}), 1496)
        for name, proof in d["assets"].items():
            rows = {h:x for h,x in items.items() if x["paths"][0].split("/")[0] == name}
            manifest = dict(schema=records["schema"], source_plan_sha256=d["plan"],
                            scope="Development and initial snapshots. No additional training credit.", objects=rows)
            self.assertEqual(proof["objects"], len(rows))
            self.assertEqual(restore.digest(json.dumps(manifest, sort_keys=True).encode()), proof["manifest_sha256"])
            key = next(iter(rows.values()))["paths"][0]
            self.assertEqual(restore.resolve(key)["archive"], proof["name"])
        for name in ("duplicates", "replicas"):
            table = restore.read(restore.HERE/(name+".json"))
            self.assertEqual(table["count"], len(table["files"]))
            self.assertEqual(table["bytes"], sum(x[1] for x in table["files"].values()))
            self.assertTrue(set(table["files"]).isdisjoint(x[0] for x in table["files"].values()))
            for k in list(table["files"])[::75]:
                self.assertEqual(restore.resolve(k)["sha256"], table["files"][k][2])
        with self.assertRaises(ValueError):
            restore.resolve("../elsewhere.pt")

    def test_selective_archive_and_no_clobber(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            file = base/"sample.zip"
            raw = b"example of exact contents"
            with zipfile.ZipFile(file, "x") as z:
                z.writestr("objects/sample.pt", raw)
            spec = dict(member="objects/sample.pt", sha256=restore.digest(raw), size=len(raw),
                        archive_sha256=restore.digest(file.read_bytes()), retained="input.pt")
            out = base/"out.pt"
            restore.restore(spec, out, package=file)
            self.assertEqual(out.read_bytes(), raw)
            with self.assertRaises(FileExistsError):
                restore.restore(spec, out, package=file)
            (base/"input.pt").write_bytes(raw)
            self.assertEqual(restore.content(spec, base, None), raw)
            (base/"input.pt").write_bytes(b"damaged")
            with self.assertRaises(ValueError):
                restore.content(spec, base, None)
