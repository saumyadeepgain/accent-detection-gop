"""Run a trusted local private checkpoint on user-authorized audio, offline.
Output ordinal dataset-group scores; not probabilities or person attributes.
"""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import soundfile as sf
from features import describe
from train_local import normscore


def run(audio, checkpoint, source=None):
    audio = Path(audio)
    checkpoint = Path(checkpoint)
    if not audio.is_file() or not checkpoint.is_file():
        raise ValueError("Expected audio and locally created checkpoint")
    # joblib files may execute code. Only use your own locally produced checkpoint.
    d = joblib.load(checkpoint)
    wave, sr = sf.read(audio, dtype="float32", always_2d=True)
    vals = describe(wave, sr)
    views = {v for m in d["models"] for v in m["view"]}
    if any(v.startswith("wavlm") for v in views):
        if source is None:
            raise ValueError("A local pinned WavLM source is required")
        from extract_wavlm import PIN, WavLMModel, extract, sha256_stream, torch

        source = Path(source)
        with (source / "pytorch_model.bin").open("rb") as f:
            if sha256_stream(f) != PIN:
                raise ValueError("encoder hash mismatch")
        torch.set_num_threads(2)
        enc = WavLMModel.from_pretrained(source, local_files_only=True).eval()
        enc.encoder.layers = torch.nn.ModuleList(list(enc.encoder.layers[:9]))
        vals.update(extract(enc, wave, sr))
    scores = []
    for m in d["models"]:
        x = np.concatenate([vals[v] for v in m["view"]])[None, :]
        z = m["model"].decision_function(x)
        scores.append(normscore(z) if d["ensemble"] else z)
    result = np.mean(scores, axis=0)[0]
    return {
        "dataset_group_comparison_scores": dict(zip(d["labels"], map(float, result), strict=True)),
        "score_kind": "Uncalibrated model decision scores; not probabilities",
        "top_dataset_group": d["labels"][int(result.argmax())],
        "use_limit": (
            "For private academic research of archive grouping only. Cannot establish a "
            "speaker's origin, first language, identity, proficiency or suitability for employment."
        ),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("audio")
    p.add_argument("trusted_local_checkpoint")
    p.add_argument("--wavlm-source", default=None)
    a = p.parse_args()
    print(
        json.dumps(
            run(a.audio, a.trusted_local_checkpoint, a.wavlm_source), indent=2, allow_nan=False
        )
    )
