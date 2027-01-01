import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from assets import HASHES, INDEX, checked, fetch


class AssetTests(unittest.TestCase):
    def test_reject_existing_mismatch_without_overwrite(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            path = base / INDEX
            path.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                fetch(base, INDEX)
            self.assertEqual(path.read_bytes(), b"changed")

    def test_reject_bad_download_before_publish(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            with patch("urllib.request.urlopen", return_value=io.BytesIO(b"bad")):
                with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                    fetch(base, INDEX)
            self.assertEqual(list(base.iterdir()), [])

    def test_verified_download_and_reuse(self):
        digest = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        with tempfile.TemporaryDirectory() as folder, patch.dict(HASHES, {INDEX: digest}):
            base = Path(folder)
            with patch("urllib.request.urlopen", return_value=io.BytesIO(b"abc")) as get:
                path = fetch(base, INDEX)
                self.assertEqual(fetch(base, INDEX), checked(path, digest))
                get.assert_called_once()
