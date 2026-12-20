"""Exercise the two former removal paths without a network or a real credential."""
import importlib.util
import sys
from pathlib import Path
import unittest
from unittest.mock import patch, Mock

ROOT = Path(__file__).resolve().parents[1]


class SharedAuth(unittest.TestCase):
    def setUp(self):
        spec = importlib.util.spec_from_file_location("publisher_test",ROOT/"tools/rf_behavior_ship_d54.py")
        self.module = m = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules,{"requests":Mock(),"fcntl":Mock()}):
            spec.loader.exec_module(m)
        self.auth = Mock()
        self.auth.exists.return_value = self.auth.is_file.return_value = True
        self.auth.unlink.side_effect = AssertionError("credential deleted by publisher")
        m.TOKEN = self.auth
        m.say = Mock()
        m.dedicated_token = Mock(return_value="fake")
        m.time = Mock()
        m.time.sleep.side_effect = AssertionError("unexpected retry")

    def test_done_preserves_credential(self):
        job = object.__new__(self.module.Shipment)
        job.release = Mock(auth="fake")
        job.process = Mock(return_value=True)
        job.report = Mock()
        job.run()
        job.report.assert_called_once_with("complete")
        self.auth.unlink.assert_not_called()

    def test_unauthorized_only_clears_in_memory(self):
        m = self.module
        release = m.Release()
        release.auth = "fake"
        release.session.request.return_value.status_code = 401
        with self.assertRaisesRegex(RuntimeError,"401"):
            release.call("GET",m.API)
        self.assertIsNone(release.auth)
        self.auth.unlink.assert_not_called()
        m.dedicated_token.return_value = "updated"
        release.call = Mock(side_effect=[dict(id=m.RID,tag_name=m.TAG,draft=False,url=m.API,
                                               upload_url=m.UPLOAD+"{?name}"),[]])
        release.refresh()
        self.assertEqual(release.auth,"updated")
