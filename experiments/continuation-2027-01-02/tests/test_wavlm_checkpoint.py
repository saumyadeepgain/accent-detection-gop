"""Checkpoint serialization only; no inference or audio claims."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    from extract_wavlm import PIN, save_partial
except ImportError:
    save_partial = None


@unittest.skipIf(save_partial is None, "Optional WavLM runtime unavailable")
class ResumeEvidence(unittest.TestCase):
    def test_atomic_partial_preserves_metadata(self):
        rows = [
            {
                "y": 0,
                "split": "train_base",
                "rank": 20,
                "wavlm6": np.arange(1536, dtype=np.float32),
                "wavlm9": np.zeros(1536, dtype=np.float32),
            }
        ]
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "cache.npz"
            save_partial(path, rows, {bytes.fromhex("a" * 64)})
            self.assertTrue(path.is_file())
            self.assertEqual(len(list(Path(d).iterdir())), 1)
            with np.load(path, allow_pickle=False) as out:
                self.assertEqual(str(out["encoder_sha256"]), PIN)
                self.assertEqual(out["digests"][0], "a" * 64)
                self.assertEqual(out["rank"][0], 20)
                np.testing.assert_array_equal(out["wavlm6"][0], rows[0]["wavlm6"])


if __name__ == "__main__":
    unittest.main()
