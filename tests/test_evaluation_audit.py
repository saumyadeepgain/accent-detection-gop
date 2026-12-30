"""Synthetic-only audit checks; no speech or model dependencies."""

import csv
import io
import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from src.evaluation_audit import main, read_rows, score_audit, split_audit

ROOT = Path(__file__).resolve().parents[1]


def rows(name):
    with (ROOT / "docs" / name).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.split = rows("synthetic_split_audit.csv")
        self.scores = rows("synthetic_gop_scores.csv")
        self.summary, self.ids = split_audit(self.split)

    def test_fixture(self):
        result = score_audit(self.scores, self.ids, 1, 5)
        self.assertEqual(result["scored"], 4)
        self.assertEqual(result["paired"], 3)
        self.assertEqual(result["failed"], 1)
        self.assertEqual(result["scored_missing_human_rating"], 1)
        self.assertEqual(result["utterance_mae"], 15)
        self.assertEqual(result["speaker_weighted_mae"], 11.25)
        self.assertEqual(result["paired_coverage"], 0.6)
        self.assertIsNone(result["speaker_cluster_bootstrap_95pct_interval"])

    def test_speaker_leakage(self):
        self.split[2]["speaker"] = self.split[0]["speaker"]
        with self.assertRaisesRegex(ValueError, "Speaker identity"):
            split_audit(self.split)

    def test_duplicate_ids(self):
        with self.assertRaisesRegex(ValueError, "Duplicate utterance"):
            split_audit(self.split + [self.split[0]])

    def test_source_holdout(self):
        with self.assertRaisesRegex(ValueError, "holdout"):
            split_audit(self.split, "fixture")
        for row in self.split:
            if row["split"] == "test":
                row["source"] = "held"
        summary, _ = split_audit(self.split, "held")
        self.assertTrue(summary["declared_single_source_holdout_checked"])

    def test_split_coverage(self):
        with self.assertRaises(ValueError):
            split_audit(self.split[1:])
        self.split[0]["split"] = "other"
        with self.assertRaises(ValueError):
            split_audit(self.split)

    def test_scores_only_complete_test(self):
        for bad in (
            self.scores[:-1],
            self.scores + [self.scores[0]],
            self.scores + [{**self.scores[0], "utt_id": "f01"}],
        ):
            with self.assertRaises(ValueError):
                score_audit(bad, self.ids, 1, 5)

    def test_bad_values(self):
        for key, value in (
            ("gop_score", "nan"),
            ("gop_score", "101"),
            ("human_score", "0"),
            ("status", "unknown"),
            ("status", "failed"),
        ):
            scores = deepcopy(self.scores)
            scores[0][key] = value
            with self.assertRaises(ValueError):
                score_audit(scores, self.ids, 1, 5)
        for low, high in ((5, 1), (-1e308, 1e308)):
            with self.assertRaises(ValueError):
                score_audit(self.scores, self.ids, low, high)

    def test_no_pairs(self):
        scores = deepcopy(self.scores)
        for row in scores:
            row["human_score"] = ""
        result = score_audit(scores, self.ids, 1, 5)
        self.assertIsNone(result["utterance_mae"])
        self.assertEqual(result["paired"], 0)

    def test_bootstrap_repeatability(self):
        split = self.split[:2]
        scores = []
        for i in range(10):
            uid = f"fixture-{i}"
            split.append({"utt_id": uid, "speaker": f"s{i}", "source": "", "split": "test"})
            scores.append(
                {"utt_id": uid, "status": "scored", "gop_score": "25", "human_score": "2"}
            )
        _, ids = split_audit(split)
        result = score_audit(scores, ids, 1, 5)
        self.assertEqual(result["speaker_cluster_bootstrap_95pct_interval"], [0, 0])
        self.assertEqual(result, score_audit(scores[::-1], ids, 1, 5))

    def test_duplicate_headers_and_missing_values(self):
        for text in ("a,a\nx,y\n", "a,b\nx\n", "a,b\nx,y,z\n"):
            with self.assertRaises(ValueError):
                read_rows(io.StringIO(text), {"a", "b"})

    def test_cli_output_safe_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "summary.json"
            args = [
                str(ROOT / "docs" / "synthetic_split_audit.csv"),
                str(ROOT / "docs" / "synthetic_gop_scores.csv"),
                "--human-min",
                "1",
                "--human-max",
                "5",
                "--synthetic",
                "--output",
                str(target),
            ]
            self.assertEqual(main(args), 0)
            self.assertEqual(json.loads(target.read_text())["scope"], "synthetic fixture")
            self.assertNotIn("f03", target.read_text())
            with self.assertRaises(SystemExit):
                main(args)


if __name__ == "__main__":
    unittest.main()
