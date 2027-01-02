"""Create public-safe source+aggregate evidence ZIP (no private model/data files)."""

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def build(evidence, target, extra=None):
    root = Path(__file__).resolve().parent
    evidence = Path(evidence)
    files = [
        "README.md",
        "protocol.md",
        "requirements.txt",
        ".gitignore",
        "features.py",
        "extract_local.py",
        "extract_wavlm.py",
        "train_local.py",
        "infer_local.py",
        "make_evidence.py",
        "evidence_template.html",
        "build_package.py",
        "tests/test_pipeline.py",
        "tests/test_wavlm_checkpoint.py",
        "tests/browser_evidence.cjs",
    ]
    files += [
        str(x)
        for f in (evidence, *([Path(extra)] if extra else []))
        for x in f.glob("*")
        if x.is_file() and x.suffix in {".json", ".html", ".md", ".txt"}
    ]
    # No private artifacts or raw/individual data.
    for f in files:
        p = Path(f)
        if (
            p.is_absolute()
            or "private" in p.parts
            or p.suffix not in {".md", ".txt", ".py", ".cjs", ".json", ".html", ""}
        ):
            raise ValueError(f"Unsafe source path: {p}")
    with ZipFile(target, "w", ZIP_DEFLATED) as z:
        for f in files:
            z.write(root / f, f)
    with ZipFile(target) as z:
        if z.testzip() is not None:
            raise ValueError("CRC error")
    print("Verified", target, len(files), "source and aggregate evidence files")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("evidence")
    p.add_argument("target")
    p.add_argument("--extra")
    a = p.parse_args()
    build(a.evidence, a.target, a.extra)
