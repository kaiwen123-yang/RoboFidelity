"""Read-only release coverage and member integrity. No network is used by tests."""
from pathlib import Path
import hashlib
import io
import json
import tempfile
import unittest
import zipfile
from unittest.mock import patch

from tools import rf_readback27 as readback


class Inventory(unittest.TestCase):
    def test_expected(self):
        index=readback.pin()
        all_items=[row for groups in index.values() for row in groups.values()]
        self.assertEqual(len(index),25)
        self.assertEqual(len(all_items),1539)
        self.assertEqual(len({row[0] for row in all_items}),1539)
        self.assertEqual(sum(row[1] for row in all_items),26004092170)
        self.assertEqual(sum(name.endswith(".mp4") for group in index.values() for name in group),3)

    def test_check_regular_data_without_extraction(self):
        def example(digest):
            f=io.BytesIO()
            with zipfile.ZipFile(f,"w",compression=zipfile.ZIP_DEFLATED) as z:
                z.writestr("r/x.txt",b"data")
                z.writestr("members.json",json.dumps({"r/x.txt":dict(bytes=4,sha256=digest)}))
            return f
        h=hashlib.sha256(b"data").hexdigest()
        result=readback.inspect(example(h),"bundle.zip")
        self.assertEqual(result["counts"],{".txt":1,".json":1})
        self.assertEqual(result["manifest_verified"],1)
        with self.assertRaisesRegex(ValueError,"catalog digest"):
            readback.inspect(example("0"*64),"bundle.zip")
        with tempfile.TemporaryDirectory() as where:
            folder=Path(where)
            data=example(h).getvalue()
            file=folder/"object.zip"
            file.write_bytes(data)
            x=hashlib.sha256(data).hexdigest()
            item=("example",file.name,[17,len(data),x])
            with patch.object(readback,"asset_location",side_effect=AssertionError("network")):
                self.assertTrue(readback.process(item,folder,{x:file},None))
                self.assertTrue(readback.process(item,folder,{},None))
                self.assertEqual(readback.read(folder/"17.json")["source"],"local")
                self.assertFalse((folder/"r").exists())
                with self.assertRaisesRegex(ValueError,"cached identity"):
                    readback.process(("changed",file.name,item[2]),folder,{},None)
