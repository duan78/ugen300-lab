"""Z6 (NEXT_WORKSTREAMS.md): models manifest + verified pull (file:// URLs, no network)."""
import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("MOCKUGEN", "1")

from ugen300 import models as um  # noqa: E402


class TestModelsManifestPull(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="ugen_models_"))
        self.store = self.tmp / "store"           # "remote" store (file:// served)
        self.models = self.tmp / "models"         # local models tree
        self.store.mkdir()
        (self.models / "zoo_bench").mkdir(parents=True)
        payload = b"\x93HEF" + b"x" * 4096
        (self.store / "yolov8n.hef").write_bytes(payload)
        (self.store / "yolov8n.hef.sha").write_text(hashlib.sha256(payload).hexdigest())
        (self.store / "big.hef").write_bytes(b"\x93HEF" + b"y" * 2048)

    def _manifest(self, **over):
        e = {
            "yolov8n.hef": {"category": "zoo", "size": 4100,
                            "url": (self.store / "yolov8n.hef").as_uri(),
                            "sha256": (self.store / "yolov8n.hef.sha").read_text()},
            "big.hef": {"category": "zoo", "size": 2052,
                        "url": (self.store / "big.hef").as_uri()},
        }
        e["yolov8n.hef"].update(over)
        man = {"version": 1, "models": e}
        p = self.tmp / "manifest.json"
        p.write_text(json.dumps(man), encoding="utf-8")
        return p

    def test_category_and_url_patterns(self):
        self.assertEqual(um.category_for("yolov8n.hef"), "zoo")
        self.assertEqual(um.category_for("Llama3.2-1B-Instruct.hef"), "genai")
        self.assertIn("hailo-model-zoo.s3", um.url_for("zoo", "yolov8n.hef"))
        self.assertIn("dev-public.hailo.ai", um.url_for("genai", "Llama3.2-1B-Instruct.hef"))

    def test_build_manifest_scans_tree(self):
        (self.models / "zoo_bench" / "local.hef").write_bytes(b"\x93HEF" + b"z" * 10)
        man = um.build_manifest(self.models)
        self.assertIn("local.hef", man["models"])
        self.assertEqual(man["models"]["local.hef"]["category"], "zoo")
        self.assertIn("ModelZoo/Compiled/v5.5.0/hailo10h/local.hef", man["models"]["local.hef"]["url"])
        self.assertNotIn("sha256", man["models"]["local.hef"])

    def test_pull_ok_and_hash_recorded(self):
        mp = self._manifest()
        rows = um.pull(["big.hef"], mp, self.models)
        self.assertEqual(rows[0]["status"], "ok")
        dest = self.models / "zoo_bench" / "big.hef"
        self.assertTrue(dest.exists())
        self.assertEqual(len(dest.read_bytes()), 2052)
        # hash was filled back into the manifest after a verified download
        man = json.loads(mp.read_text(encoding="utf-8"))
        self.assertEqual(len(man["models"]["big.hef"].get("sha256", "")), 64)
        # second pull: already present
        rows = um.pull(["big.hef"], mp, self.models)
        self.assertEqual(rows[0]["status"], "exists")

    def test_pull_refuses_corrupt_file(self):
        # tamper the store AFTER computing the manifest hash: the download must be rejected
        mp = self._manifest()
        (self.store / "yolov8n.hef").write_bytes(b"TAMPERED" * 512 + b"TTTT")  # exactly 4100 bytes, like the original payload
        rows = um.pull(["yolov8n.hef"], mp, self.models)
        self.assertEqual(rows[0]["status"], "error")
        self.assertIn("sha256 mismatch", rows[0]["error"])
        self.assertFalse((self.models / "zoo_bench" / "yolov8n.hef").exists())
        self.assertFalse((self.models / "zoo_bench" / "yolov8n.hef.part").exists())

    def test_pull_unknown_and_missing_url(self):
        mp = self._manifest()
        rows = um.pull(["nope.hef"], mp, self.models)
        self.assertEqual(rows[0]["status"], "error")
        self.assertIn("not in manifest", rows[0]["error"])


if __name__ == "__main__":
    import unittest as _u
    _u.main()
