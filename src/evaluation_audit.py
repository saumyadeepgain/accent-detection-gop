"""Offline split-integrity and held-out GOP score audit; no audio/model calls.

Input rows contain local pseudonyms only. Outputs aggregate counts and scores,
never source paths, utterance IDs, speaker IDs, labels or transcripts.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path
from typing import TextIO

SPLITS = ("train", "val", "test")
MAX_ROWS = 100_000


def read_rows(stream: TextIO, required: set[str]) -> list[dict[str, str]]:
    reader = csv.DictReader(stream)
    header = reader.fieldnames or []
    if len(set(header)) != len(header) or not required <= set(header):
        raise ValueError("Missing or duplicate required CSV header")
    rows = []
    for row in reader:
        if len(rows) >= MAX_ROWS:
            raise ValueError("CSV exceeds the local 100,000-row audit limit")
        if None in row or any(v is None for v in row.values()):
            raise ValueError("Malformed CSV row")
        rows.append({key: row[key].strip() for key in required})
    return rows


def split_audit(rows: list[dict[str, str]], holdout_source: str = "") -> tuple[dict, dict]:
    """Require unique utterance IDs and disjoint saved speaker identities."""
    by_id = {}
    speaker_splits = defaultdict(set)
    speakers = defaultdict(set)
    counts = dict.fromkeys(SPLITS, 0)
    for row in rows:
        uid, speaker, source, split = (row[k] for k in ("utt_id", "speaker", "source", "split"))
        if not uid or not speaker or split not in SPLITS:
            raise ValueError("Invalid split row")
        if uid in by_id:
            raise ValueError("Duplicate utterance ID in saved split")
        if holdout_source and (split == "test") != (source == holdout_source):
            raise ValueError("Source holdout does not match the declared test source")
        by_id[uid] = row
        speaker_splits[speaker].add(split)
        speakers[split].add(speaker)
        counts[split] += 1
    if any(counts[s] == 0 for s in SPLITS):
        raise ValueError("Train, validation and test must each contain utterances")
    if any(len(parts) > 1 for parts in speaker_splits.values()):
        raise ValueError("Speaker identity appears across split boundaries")
    summary = {
        "utterances_per_split": counts,
        "speaker_keys_per_split": {s: len(speakers[s]) for s in SPLITS},
        "declared_single_source_holdout_checked": bool(holdout_source),
        "saved_speaker_key_disjoint": True,
        "limitations": "Saved identifiers only; no audio duplicate or cross-corpus identity check.",
    }
    return summary, by_id


def score_number(value: str, low: float, high: float) -> float:
    try:
        value_num = float(value)
    except ValueError:
        raise ValueError("Invalid numeric score") from None
    if not math.isfinite(value_num) or not low <= value_num <= high:
        raise ValueError("Score must be finite and inside the declared scale")
    return value_num


def percentile(values: list[float], p: float) -> float:
    pos = p * (len(values) - 1)
    lo = int(pos)
    hi = math.ceil(pos)
    return values[lo] + (values[hi] - values[lo]) * (pos - lo)


def score_audit(
    scores: list[dict[str, str]], by_id: dict, human_min: float, human_max: float
) -> dict:
    """Report held-out GOP review-score agreement, missingness and failures."""
    if not (
        math.isfinite(human_min)
        and math.isfinite(human_max)
        and human_min < human_max
        and math.isfinite(human_max - human_min)
    ):
        raise ValueError("Invalid human-score scale")
    test_ids = {u for u, row in by_id.items() if row["split"] == "test"}
    seen = set()
    errors = []
    by_speaker = defaultdict(list)
    failed = missing_ratings = scored = human_available = 0
    for row in scores:
        uid, status, model, human = (
            row[k] for k in ("utt_id", "status", "gop_score", "human_score")
        )
        if uid not in test_ids or uid in seen:
            raise ValueError("Score rows must be unique and confined to the saved test split")
        seen.add(uid)
        if status not in ("scored", "failed"):
            raise ValueError("Status must be scored or failed")
        human_norm = None
        if human:
            human_norm = 100 * (
                (score_number(human, human_min, human_max) - human_min) / (human_max - human_min)
            )
            human_available += 1
        if status == "failed":
            if model:
                raise ValueError("Failed rows cannot carry a model score")
            failed += 1
            continue
        model_num = score_number(model, 0, 100)
        scored += 1
        if human_norm is None:
            missing_ratings += 1
            continue
        err = model_num - human_norm
        errors.append(err)
        by_speaker[by_id[uid]["speaker"]].append(abs(err))
    if seen != test_ids:
        raise ValueError("Every held-out utterance must have a score or explicit failed row")
    means = [statistics.mean(v) for _, v in sorted(by_speaker.items())]
    # Cluster bootstrap estimates speaker-weighted MAE on paired complete records.
    # Suppress intervals below 10 independent saved speaker keys; no inferential
    # claim is warranted with a tiny synthetic fixture.
    interval = None
    if len(means) >= 10:
        rng = random.Random(1729)
        draws = sorted(statistics.mean(rng.choices(means, k=len(means))) for _ in range(1000))
        interval = [percentile(draws, 0.025), percentile(draws, 0.975)]
    return {
        "test_utterances": len(test_ids),
        "scored": scored,
        "failed": failed,
        "human_ratings_available": human_available,
        "scored_missing_human_rating": missing_ratings,
        "paired": len(errors),
        "scoring_coverage": scored / len(test_ids),
        "paired_coverage": len(errors) / len(test_ids),
        "paired_speaker_keys": len(means),
        "utterance_mae": statistics.mean(map(abs, errors)) if errors else None,
        "utterance_signed_error": statistics.mean(errors) if errors else None,
        "speaker_weighted_mae": statistics.mean(means) if means else None,
        "speaker_cluster_bootstrap_95pct_interval": interval,
        "human_scale": [human_min, human_max],
        "limits": (
            "Available paired scores only; failures and missing ratings may bias agreement. "
            "Linear human-scale conversion must be justified before applying these metrics."
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split_csv", type=Path)
    parser.add_argument("score_csv", type=Path)
    parser.add_argument("--human-min", type=float, required=True)
    parser.add_argument("--human-max", type=float, required=True)
    parser.add_argument("--holdout-source", default="")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    try:
        with args.split_csv.open(encoding="utf-8-sig", newline="") as f:
            split, by_id = split_audit(
                read_rows(f, {"utt_id", "speaker", "source", "split"}), args.holdout_source
            )
        with args.score_csv.open(encoding="utf-8-sig", newline="") as f:
            metric = score_audit(
                read_rows(f, {"utt_id", "status", "gop_score", "human_score"}),
                by_id,
                args.human_min,
                args.human_max,
            )
        output = (
            json.dumps(
                {
                    "scope": "synthetic fixture"
                    if args.synthetic
                    else "local supplied score audit",
                    "split": split,
                    "heldout_gop": metric,
                    "warning": "No identity, proficiency, diagnostic or accent-discrimination use.",
                },
                indent=2,
                allow_nan=False,
            )
            + "\n"
        )
        if args.output:
            with args.output.open("x", encoding="utf-8") as f:
                f.write(output)
        else:
            print(output, end="")
    except (ValueError, OSError):
        # Do not leak local raw values, file paths or speaker identifiers in CLI logs.
        parser.exit(
            2,
            "Audit failed: check CSV schema, split isolation, "
            "score coverage/scale and output path.\n",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
