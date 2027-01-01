# Accent archive continuation — evaluation-first CPU research

This is a reproducible research extension to the latest six-label acoustic pilot, not a person-level accent or proficiency assessor. It preserves the original 72 test entries, identifies the 48 validation entries used for model selection, and adds authorized local recordings to the training pool while reserving a new five-label stress test. The original report has a known 27.78% accuracy; any new results are explicitly benchmark-specific.

## Data origin and license
- [The Speech Accent Archive, George Mason University](https://accent.gmu.edu/about/); [official download/access page](https://accent.gmu.edu/download/). The archive is licensed CC BY-NC-SA 4.0 (educational/private noncommercial use only under terms; verify adaptation and redistribution requirements).
- Exact prior dataset mirror/revision: [pinned archive](https://huggingface.co/datasets/utkarsh-mujumdar/speech_accent_archive_dataset/tree/9e817a43be13d8a78f14880f5927d5b6270b11a4/data), three parquet files named train-00000-of-00003, train-00001-of-00003 and train-00002-of-00003. Expected SHA-256 digests in extract_local.py. The mirror's data card omits license metadata; source archive license is the basis for this private academic study. No raw data, per-record feature cache, speaker filenames or weights are published.
- All entries are recordings of the same English reading; labels English, Spanish, Arabic, Mandarin, French and Korean are archive filename native-language categories, not a model's authority to infer personal attributes or proficiency.
- Exact decoded waveform duplicates rejected; filenames are proxy group units, not independently verified speaker identity. Cross-device/corpus leakage and generalization remain unresolved.

## Run locally using licensed data
1. Create a Python virtual environment and install requirements:
```bash
python -m pip install -r requirements.txt
mkdir -p private evidence
```
2. Download the three exact authorized source parquet files from pinned revision into private/archive0.parquet, private/archive1.parquet, private/archive2.parquet. Do not put them in Git.
3. Run extract and training. The optional encoder input can be omitted for acoustic-only model:
```bash
python extract_local.py private private/features.npz
python -m unittest discover -s tests -v
python train_local.py private/features.npz evidence private
```
4. For optional pinned WavLM Base Plus experiment, use [model revision](https://huggingface.co/microsoft/wavlm-base-plus/tree/4c66d4806a428f2e922ccfa1a962776e232d487b) and install a CPU PyTorch 2.7.1 wheel from official index, then Transformers 4.52.4. Download config.json and pytorch_model.bin into private/wavlm. Its expected digest is checked before any model load. The optional checkpoint preserves private intermediate feature rows atomically every 25 entries so later runs can resume; it must remain private. Use only local files; no cloud inference:
```bash
python extract_wavlm.py private private/wavlm_features.npz --threads 2 --checkpoint private/wavlm_partial.npz
python train_local.py private/features.npz evidence private --encoder-cache private/wavlm_features.npz
```
5. Run private inference only on audio you may process:
```bash
python infer_local.py sample.wav private/selected_models.joblib --wavlm-source private/wavlm
```
The checkpoint is Python joblib. Never load an untrusted external joblib file; this project expects only its locally generated checkpoint. Never present the scores as calibrated percentages or as facts about an individual's identity, nationality, first language, skills or competence.

## Evidence
protocol.md documents the fixed selection before any new validation or test outcome was seen. Aggregate metrics and validation grid are written to evidence/; no per-record prediction or identity is exported. The test suite uses synthetic waveform **only** for engineering assertions. Training and evaluation above use real authorized archive files. File hashes establish exact source provenance, not fairness or external validity.

See the companion evidence page for the measured run, uncertainty and known limitations. The acoustic validation-selected ensemble reached 37/72 (51.39%) against an exactly reproduced 20/72 (27.78%) baseline on the reused six-label benchmark, macro-F1 .508 versus .279. The separately reserved five-label coverage stress set yielded 17/40 (42.50%); Korean had no extra entries. These are small, corpus-specific experiments and not deployment evidence.

### Completed frozen-neural extension
The pinned WavLM Base Plus encoder completed all 530 rows. A second predeclared selection run (331 candidates; 48 validation rows only) selected the expanded-train WavLM layer-6 pooled ridge model (alpha 1000, validation 36/48). On the same reused 72-record six-label benchmark it scored **52/72 (72.22%)**, macro-F1 **.70679**, versus the exactly reproduced 20/72 (27.78%) baseline. The second predeclared evaluation of the same separately reserved five-covered-group stress cohort reached **26/40 (65.00%)**, macro-F1 .64551. The stress cohort had already been evaluated in the acoustic fallback, so it is not a new blind test. Both selection grids were locked beforehand; no holdout-based tuning. The results remain corpus-specific, private noncommercial academic research, not personal or external-corpus validation.
