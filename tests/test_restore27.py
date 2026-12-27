import json
from pathlib import Path
import tempfile
import unittest
import zipfile

from tools import rf_restore27 as restore


class Restore(unittest.TestCase):
    def test_catalogue_counts_and_release_identity(self):
        directory = restore.HERE
        src = restore.read(directory/"sources.json")
        published = src["releases"]
        old = restore.read(directory.parent/"review26/releases.json")
        groups = {k:v["assets"] for k,v in old["releases"].items()}
        groups["rf-dev26-20261226"] = published["dev26"]
        self.assertEqual(published["totals"]["assets"],sum(len(x) for x in groups.values()))
        self.assertEqual(published["totals"]["bytes"],sum(v[1] for z in groups.values() for v in z.values()))
        for name, items in groups.items():
            row=published["rf"][name]
            self.assertEqual(row["assets"],len(items))
            self.assertEqual(row["bytes"],sum(x[1] for x in items.values()))
            self.assertEqual(sum(k.endswith(".zip") for k in items),
                sum(row.get(k,0) for k in ("full_zips","range_zips","verified_catalog_zips")))
        predecessor=restore.read(directory.parent/"review26/p08.json")["releases"]
        self.assertEqual(sum(len(z["rows"]) for z in predecessor.values()),published["predecessor"]["valid"])
        self.assertEqual(sum(r["raw_bytes"] for z in predecessor.values() for r in z["rows"].values()),
                         published["predecessor"]["read_D57_raw"])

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

    def test_delivered_reverse_order_recovery(self):
        root=restore.HERE
        d=restore.read(root/"resume-clean.json")
        linked=restore.read(root/"joint64-results.json")["_evidence"]["verified_ledger"]
        self.assertEqual(d["proof"]["resume27"],linked)
        self.assertEqual(d["count"],149)
        self.assertEqual(len(d["files"]),d["count"])
        self.assertEqual(sum(row[1] for row in d["files"].values()),169869207)
        for name,(other,n,h) in d["files"].items():
            self.assertEqual(name.replace("/d2-","/d1-"),other)
            z=restore.resolve(name)
            self.assertEqual(z["member"],name.split("/",1)[1])
            self.assertEqual([z["retained"],z["size"],z["sha256"]],[other,n,h])
            self.assertEqual(z["archive_sha256"],linked["sha256"])
        video=restore.read(root/"video.json")
        self.assertTrue(video["full_readback"])
        self.assertEqual({v[3] for v in d["released_media"].values()},{video["poses"],video["sha256"]})

    def test_same_hand_evidence(self):
        bank=restore.read(restore.HERE/"palm-clean.json")
        pub=restore.read(restore.HERE/"hand-results.json")["_evidence"]["verified_ledger"]
        self.assertEqual(bank["proof"]["palm27"],pub)
        self.assertEqual(bank["whole_package"]["manifest_verified"],1284)
        self.assertEqual(bank["count"],len(bank["files"]))
        self.assertEqual(bank["bytes"],sum(v[1] for v in bank["files"].values()))
        for path,record in bank["files"].items():
            self.assertEqual(path.split("/")[-2:],record[0].split("/")[-2:])
            self.assertNotIn(record[0],bank["files"])
            self.assertTrue("-shared/" in record[0] or "-solo1/" in record[0])
            self.assertNotIn("swap.pt",path)
        for f in list(bank["files"])[::30]:
            self.assertEqual(restore.resolve(f)["archive_sha256"],pub["sha256"])

    def test_guarded_restore(self):
        bank=restore.read(restore.HERE/"route-clean.json")
        self.assertEqual(bank["proof"]["route27"],
                         restore.read(restore.HERE/"kernels-results.json")["_evidence"]["verified_ledger"])
        self.assertEqual(bank["count"],48)
        self.assertEqual(bank["bytes"],sum(x[1] for x in bank["files"].values()))
        self.assertEqual(bank["whole_package"]["manifest_verified"],920)
        for key,(target,size,h) in bank["files"].items():
            self.assertEqual(key.replace("/waves/","/dynamic/"),target)
            self.assertTrue(key.endswith("/update-000452.pt") and target!=key)
            self.assertEqual(restore.resolve(key)["sha256"],h)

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
