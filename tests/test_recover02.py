import hashlib
import json
from pathlib import Path
import io
import tarfile
import tempfile
import unittest

from tools import rf_recover02 as r,rf_proof02 as ledger


class TarEvidence(unittest.TestCase):
    def test_every_affected_directory_is_reconstructed(self):
        data=ledger.read(ledger.ROOT/"data/review02/p08-recovery.json")
        observed=ledger.verify(data)
        self.assertEqual(observed,data["counts"])
        self.assertEqual(observed["assets"],157)
        self.assertEqual((observed["recovered"],observed["kept"]),(1712,3965))
        self.assertEqual(observed["archive_bytes"],10362275840)
        self.assertEqual(observed["recovered_bytes"],10250836827)
        self.assertEqual(observed["kept_bytes"],101691638)
        self.assertEqual(len(observed["tags"]),5)
        data["tasks"].pop(next(iter(data["tasks"])))
        with self.assertRaises(ValueError):
            ledger.verify(data)

    def test_prior_paths_and_nonoverlapping_scope(self):
        base=Path(__file__).resolve().parents[1]/"data"
        paths=json.loads((base/"review02/p08-paths.json").read_bytes())["tasks"]
        before=json.loads((base/"review26/p08.json").read_bytes())["releases"]
        site=json.loads((base/"review02/site.json").read_bytes())
        self.assertEqual(len(paths),157)
        self.assertEqual(sum(len(x["files"]) for x in paths.values()),1712)
        self.assertEqual(sum(sum(x["files"].values()) for x in paths.values()),10250836827)
        for key,z in paths.items():
            row=before[z["tag"]]["rows"][key]
            self.assertEqual([z[k] for k in ("asset_id","part_bytes","part_sha256")],
                             [row[k] for k in ("asset_id","tar_bytes","tar_sha256")])
            self.assertEqual(site["D57"][z["tag"]]["changed_tasks_and_source_assets"][key],row["asset_id"])
            self.assertEqual(z["part"],key+"-0000.tar")
        usage=json.loads((base/"review02/extent-sharing.json").read_bytes())
        self.assertEqual(usage["before_extent_bytes"]-usage["after_extent_bytes"],usage["saved_extent_bytes"])
        self.assertEqual(sum(usage["by_batch"].values()),usage["files"])
        self.assertEqual(usage["files"]-usage["groups"],usage["duplicate_files"])
        self.assertTrue(all(site["development"][key]["ledger"]["id"]==v
                            for key,v in usage["records"].items()))
        self.assertTrue(usage["all_hashes_equal"] and usage["all_paths_inodes_links_and_mtimes_equal"])

    def build(self,extra=""):
        buf=io.BytesIO()
        name="P04-dev-P8-case"
        spec=dict(tag="p04-dev-abcd12345678",files={"x.pt":3},asset_id=9,part=name+"-0000.tar")
        prefix=r.expected_prefix(name,spec)
        rows={}
        with tarfile.open(fileobj=buf,mode="w") as z:
            for file,b in [("result.json",b"{}"),("x.pt",b"abc")]:
                t=tarfile.TarInfo(prefix+file)
                t.size=len(b)
                z.addfile(t,io.BytesIO(b))
                rows[file]=[t.size,hashlib.sha256(b).hexdigest()]
            if extra:
                m=tarfile.TarInfo(extra)
                z.addfile(m,io.BytesIO())
        raw=buf.getvalue()
        spec.update(part_sha256=hashlib.sha256(raw).hexdigest(),part_bytes=len(raw))
        return raw,name,spec,rows

    def test_full_body_and_old_inventory_are_both_required(self):
        buf,name,spec,rows=self.build()
        result=r.stream(name,spec,io.BytesIO(buf))
        basis=rows['result.json']
        survivor={"result.json":basis}
        old=[2,5,r.digest_index(rows),basis[1]]
        proof=r.reconcile(name,spec,result,survivor,old)
        self.assertEqual(proof["retired"]["x.pt"],rows["x.pt"])
        with self.assertRaises(ValueError):
            r.reconcile(name,spec,result,survivor,[2,5,"no",basis[1]])
        with self.assertRaises(ValueError):
            r.stream(name,spec,io.BytesIO(buf[:-1]+b"x"))
        with self.assertRaises(ValueError):
            r.stream(name,spec,io.BytesIO(buf+b"x"))
        with self.assertRaises(ValueError):
            r.stream(name,spec,io.BytesIO(buf[:-1]))

    def test_traversal_is_rejected_without_extraction(self):
        buf,name,spec,_=self.build("../unsafe")
        with self.assertRaises(ValueError):
            r.stream(name,spec,io.BytesIO(buf))

    def test_directory_and_single_member_restore(self):
        buf,key,record,rows=self.build()
        now={"result.json":rows["result.json"]}
        prior=[2,5,r.digest_index(rows),rows["result.json"][1]]
        x=r.reconcile(key,record,r.stream(key,record,io.BytesIO(buf)),now,prior)
        x.update(kept=now,retained_index_sha256=r.digest_index(now))
        self.assertEqual(ledger.check_group(key,record,x,prior)["recovered_bytes"],3)
        with self.assertRaises(ValueError):
            ledger.check_group(key,record,{**x,"retained_index_sha256":"wrong"},prior)
        with tempfile.TemporaryDirectory() as td:
            parent=Path(td)
            f=parent/"old.tar"
            f.write_bytes(buf)
            output=parent/"new.pt"
            ledger.recover(key,"x.pt",record,x,f)
            self.assertFalse(output.exists())
            ledger.recover(key,"x.pt",record,x,f,output)
            self.assertEqual(output.read_bytes(),b"abc")
            with self.assertRaises(ValueError):
                ledger.recover(key,"x.pt",record,x,f,output)
            with self.assertRaises(ValueError):
                ledger.recover(key,"../x.pt",record,x,f)
            f.write_bytes(buf[:-1]+b"x")
            with self.assertRaises(ValueError):
                ledger.recover(key,"x.pt",record,x,f,parent/"bad.pt")
            self.assertFalse((parent/"bad.pt").exists())
