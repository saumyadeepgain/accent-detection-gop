# Offline evaluation audit: split integrity and pronunciation-score agreement

The original pipeline reports correlations and per-phone discrimination metrics.
This independent optional audit adds strict saved-split integrity, complete
failure accounting, and speaker-weighted uncertainty before interpreting
held-out **GOP review scores**. It does not classify accents, infer identity or
origin, rate users' proficiency, compare demographic groups, change the original
evaluation/training pipeline, or run an audio or speech model. No real speech,
transcript, audio path, voice biometric, checkpoint or dataset is bundled.

## What the audit adds

- Read the existing saved split CSV schema (utt_id, speaker, source, split;
  the original accent column, if present, is ignored). Reject missing IDs,
  duplicate utterance assignments, invalid/empty splits and overlapping
  saved speaker keys. Optionally enforce one declared held-out source.
- Require exactly one score-status row per held-out utterance; reject unknown
  or training/validation IDs. Report both scoring and paired-rating coverage,
  counting failures explicitly instead of silently discarding them.
- Compare GOP scores on a 0–100 scale with independently supplied human
  ratings **only if a documented linear scale conversion is meaningful**.
  Report per-utterance mean absolute error and signed error, and the equal-weight
  mean of each saved speaker key's MAE. These are agreement diagnostics, not
  evidence of learning, pronunciation correctness, or clinical validity.
- For at least ten paired saved speaker keys, a deterministic 1,000-resample
  cluster bootstrap reports an approximate percentile interval for equal-speaker
  MAE. It is descriptive, conditional on observed paired records and the sampled
  speakers, not independent external validation. Smaller samples omit the
  interval. Cross-corpus duplicate humans and audio copies cannot be detected
  by saved keys; independently audit authorized corpus provenance before any
  evaluation claim.

## Reproduce with the invented score fixture

Run at the repository root with Python 3.10+ standard library only. No internet,
training, audio decode or model weights are needed.

```sh
python -m unittest discover -s tests -p "test_evaluation_audit.py" -v
python -m src.evaluation_audit docs/synthetic_split_audit.csv docs/synthetic_gop_scores.csv --human-min 1 --human-max 5 --synthetic
```

The tiny fixture contains five fictional test utterances: four score successes,
one failure, one successful row without a human rating, and three paired rows
across two fictional speaker keys.

| Synthetic diagnostic | Value |
| --- | ---: |
| Scoring coverage | 4/5 (80%) |
| Paired coverage | 3/5 (60%) |
| Utterance MAE | 15.00 scale points |
| Mean signed error (model minus converted rating) | +15.00 scale points |
| Equal-speaker MAE | 11.25 scale points |
| Cluster bootstrap | Not reported (2 paired speaker keys) |

These invented scores exercise failure and weighting logic only; they are **not**
a real model evaluation, evidence of improvement or real-speech accuracy.

## Private local use

Keep your authorized, consented evaluation material outside Git. The optional
score CSV schema is `utt_id,status,gop_score,human_score`: use the same stable
local utterance key as the saved split, one row per test record; status is
`scored` or `failed`, failed rows must have empty model scores, human rating
may be blank. Explicitly record all decode/alignment/scoring failures. The
original GOP JSONL contains paths/transcripts and does not itself contain the
complete score CSV schema; join its scores and independent human ratings to the
saved test keys **locally**, with exact provenance and completeness checks.
Do not export those original JSONL records.

```sh
python -m src.evaluation_audit /local/private/split.csv /local/private/gop_scores.csv --human-min 1 --human-max 5 --output /local/private/new_audit.json
```

Select real rating endpoints from the annotation protocol. The optional
`--holdout-source` checks whether every test row has that source and no non-test
row has it; it is not an identity linkage across corpora. Existing output paths
are not overwritten. The output contains aggregate-only evidence; review
disclosure risk and consent before sharing small group-level summaries. Never
apply individual scores in hiring, education selection, immigration, surveillance
or discriminatory decision-making.

This is separate from the native training pipeline and its existing metrics. Full
native tests, original model inference and real-data opt-in evaluation remain
unrun in this packaging review. No claims about real user benefit are made.
