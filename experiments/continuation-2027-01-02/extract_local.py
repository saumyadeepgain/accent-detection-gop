"""Local pinned archive extraction; produces private feature cache, no raw audio output."""

import argparse
import hashlib
import io
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from features import describe

LABELS = ["English", "Spanish", "Arabic", "Mandarin", "French", "Korean"]
SEED = 42
EXPECTED_SHA = [
    "ad839ed26a85ca2835877cd21df98f3abdab8ea0b537fde6529dc9078a85b7d0",
    "0b211237e599274e5bdea9ba92ed321f48257c578956996ed10d8558328abf64",
    "13c1681ec173daedc2bd14db9e5bfdeca3463d04379aa52b0831d97280a4e655",
]


def sha256_stream(stream):
    """Hash an open binary file portably on Python 3.10+."""
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(chunk)
    return digest.hexdigest()


def plan(names):
    if len(names) != len(set(names)) or len(names) != 2138:
        raise ValueError("Pinned archive population mismatch")
    rng = random.Random(SEED)
    rec = {}
    available = []
    for y, label in enumerate(LABELS):
        group = sorted(n for n in names if re.fullmatch(label.lower() + r"\d+\.mp3", n))
        if len(group) < 52:
            raise ValueError("Not enough original records")
        rng.shuffle(group)
        available.append(len(group))
        forced = min(len(group), 124) if len(group) >= 60 else 52
        for rank, n in enumerate(group[:forced]):
            split = (
                "benchmark_test"
                if rank < 12
                else "validation"
                if rank < 20
                else "train_base"
                if rank < 52
                else "fresh_test"
                if rank < 60
                else "train_extra"
            )
            # 32 base + cap 64 extra = 96 per label.
            if n in rec:
                raise ValueError("duplicate filename")
            rec[n] = (y, split, rank)
    return rec, available


def run(source, out):
    source = Path(source)
    out = Path(out)
    files = [source / f"archive{i}.parquet" for i in range(3)]
    for i, p in enumerate(files):
        with p.open("rb") as s:
            d = sha256_stream(s)
        if d != EXPECTED_SHA[i]:
            raise ValueError(f"shard {i} digest mismatch")
    names = []
    for p in files:
        names += (
            pq.ParquetFile(p)
            .read(columns=["audio.path"], use_threads=False)["audio"]
            .combine_chunks()
            .field("path")
            .to_pylist()
        )
    lookup, available = plan(names)
    rows = []
    digests = set()
    selected = len(lookup)
    for p in files:
        for batch in pq.ParquetFile(p).iter_batches(16, columns=["audio"], use_threads=False):
            for item in batch.column(0):
                name = item["path"].as_py()
                if name not in lookup:
                    continue
                wave, sr = sf.read(
                    io.BytesIO(item["bytes"].as_py()), dtype="float32", always_2d=True
                )
                digest = hashlib.sha256(wave.tobytes()).digest()
                if digest in digests:
                    raise ValueError("Decoded waveform overlap; do not continue")
                digests.add(digest)
                y, part, rank = lookup.pop(name)
                try:
                    vals = describe(wave, sr)
                except Exception as e:
                    raise RuntimeError(
                        f"Feature extraction aborted at label {y} rank {rank}: {e}"
                    ) from e
                rows.append(dict(y=y, split=part, rank=rank, **vals))
                if len(rows) % 25 == 0:
                    print(f"Encoded {len(rows)}/{selected}", flush=True)
    if lookup:
        raise ValueError("Missing planned audio entries")
    rows.sort(key=lambda x: (x["y"], x["rank"]))
    arrays = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    np.savez_compressed(out, **arrays)
    print(
        "Completed",
        len(rows),
        "available",
        available,
        "counts",
        Counter((r["split"], r["y"]) for r in rows),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source")
    p.add_argument("out")
    args = p.parse_args()
    run(args.source, args.out)
