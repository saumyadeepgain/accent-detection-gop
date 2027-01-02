"""Leakage-conscious CPU model study: select by validation, then evaluate holdouts once."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import joblib
import numpy as np
from scipy.stats import binomtest
from sklearn import __version__ as sklearn_version
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

LABELS = ["English", "Spanish", "Arabic", "Mandarin", "French", "Korean"]
VIEWS = [
    ("legacy",),
    ("mfcc",),
    ("mel",),
    ("temporal",),
    ("prosody",),
    ("mfcc", "mel", "temporal"),
    ("legacy", "mfcc", "mel", "temporal", "prosody"),
]
# Predeclared candidate grid. All transforms fit on training only.
GRID = (
    [("ridge", a) for a in (1, 10, 100, 1000)]
    + [("linear_svm", c) for c in (0.01, 0.1, 1)]
    + [("rbf", c) for c in (0.5, 2, 8)]
    + [("logistic", c) for c in (0.01, 0.1, 1)]
    + [("pca_rbf", c) for c in (2, 8)]
)
POOL = ["base", "expanded"]


class FrozenCandidate:
    def __init__(self, view, model):
        self.view = tuple(view)
        self.model = model

    def scores(self, arrays, mask):
        f = np.concatenate([arrays[k][mask] for k in self.view], axis=1)
        return self.model.decision_function(f)

    def predict(self, arrays, mask):
        return self.scores(arrays, mask).argmax(1)


def model(name, param, balanced):
    cw = "balanced" if balanced else None
    if name == "ridge":
        clf = RidgeClassifier(alpha=param, class_weight=cw)
    elif name == "linear_svm":
        clf = LinearSVC(C=param, class_weight=cw, dual="auto", random_state=42, max_iter=4000)
    elif name == "rbf":
        clf = SVC(
            C=param, class_weight=cw, kernel="rbf", gamma="scale", decision_function_shape="ovr"
        )
    elif name == "logistic":
        clf = LogisticRegression(C=param, class_weight=cw, max_iter=1500, random_state=42)
    elif name == "pca_rbf":
        return make_pipeline(
            StandardScaler(),
            PCA(n_components=24, random_state=42, svd_solver="randomized"),
            SVC(C=param, class_weight=cw, gamma="scale", decision_function_shape="ovr"),
        )
    else:
        raise ValueError(name)
    return make_pipeline(StandardScaler(), clf)


def normscore(scores):
    centered = scores - scores.mean(axis=1, keepdims=True)
    return centered / np.maximum(np.sqrt(np.mean(centered**2, axis=1, keepdims=True)), 1e-8)


def wilson(hit, total):
    z = 1.959963984540054
    p = hit / total
    offset = z * z / (2 * total)
    radius = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total))
    return [(p + offset - radius) / (1 + 2 * offset), (p + offset + radius) / (1 + 2 * offset)]


def metrics(y, pred):
    matrix = confusion_matrix(y, pred, labels=np.arange(6))
    counts = matrix.sum(1)
    covered = np.flatnonzero(counts)
    recall = [None if n == 0 else float(matrix[i, i] / n) for i, n in enumerate(counts)]
    hits = int((y == pred).sum())
    return {
        "correct": hits,
        "n": len(y),
        "accuracy": hits / len(y),
        "macro_f1_on_present_labels": float(
            f1_score(y, pred, labels=covered, average="macro", zero_division=0)
        ),
        "mean_recall_on_present_labels": float(np.mean([recall[i] for i in covered])),
        "recall": recall,
        "confusion_matrix": matrix.tolist(),
        "support": counts.tolist(),
        "wilson95": wilson(hits, len(y)),
        "covered_labels": [LABELS[i] for i in covered],
    }


def select_rank(records):
    return sorted(
        range(len(records)), key=lambda i: (-records[i]["macro_f1"], -records[i]["accuracy"], i)
    )


def audit(arr):
    y, split, rank = arr["y"], arr["split"], arr["rank"]
    if len(set(zip(y.tolist(), rank.tolist(), strict=True))) != len(y):
        raise ValueError("record IDs overlap")
    if not all(np.isfinite(arr[k]).all() for v in VIEWS for k in v):
        raise ValueError("non-finite features")
    for part, expected in [
        ("train_base", [32] * 6),
        ("validation", [8] * 6),
        ("benchmark_test", [12] * 6),
        ("fresh_test", [8, 8, 8, 8, 8, 0]),
    ]:
        got = np.bincount(y[split == part], minlength=6)
        if got.tolist() != expected:
            raise ValueError(f"{part} count mismatch")
    assert (rank[split == "train_base"] >= 20).all() and (rank[split == "train_base"] < 52).all()
    assert (rank[split == "benchmark_test"] < 12).all()
    assert (rank[split == "validation"] >= 12).all() and (rank[split == "validation"] < 20).all()
    assert (rank[split == "fresh_test"] >= 52).all() and (rank[split == "fresh_test"] < 60).all()
    assert (rank[split == "train_extra"] >= 60).all()
    return {
        "archive_entries_unique_proxy": True,
        "same_fixed_counts": True,
        "fresh_support": [8, 8, 8, 8, 8, 0],
        "split_record_counts": {
            p: np.bincount(y[split == p], minlength=6).tolist() for p in set(split)
        },
    }


def run(cache, output, private, encoder_cache=None):
    views = list(VIEWS)
    arr = dict(np.load(cache, allow_pickle=False))
    if encoder_cache is not None:
        enc = dict(np.load(encoder_cache, allow_pickle=False))
        for k in ("y", "rank", "split"):
            if not np.array_equal(arr[k], enc[k]):
                raise ValueError("encoder split mismatch")
        for k in ("wavlm6", "wavlm9"):
            if not np.isfinite(enc[k]).all():
                raise ValueError("invalid encoder features")
            arr[k] = enc[k]
        views += [
            ("wavlm6",),
            ("wavlm9",),
            ("wavlm6", "wavlm9"),
            ("wavlm6", "wavlm9", "mfcc", "temporal"),
        ]
    audit_values = audit(arr)
    y = arr["y"]
    split = arr["split"]
    val = split == "validation"
    # Do not access test feature or target arrays before frozen selection file is written.
    v_y = y[val]
    candidates = []
    records = []
    v_scores = []
    for training in POOL:
        tr = (split == "train_base") | (
            (split == "train_extra") if training == "expanded" else False
        )
        for v in views:
            X = np.concatenate([arr[k][tr] for k in v], axis=1)
            for name, param in GRID:
                estimator = model(name, param, training == "expanded").fit(X, y[tr])
                item = FrozenCandidate(v, estimator)
                score = item.scores(arr, val)
                prediction = score.argmax(1)
                candidates.append(item)
                v_scores.append(score)
                records.append(
                    {
                        "pool": training,
                        "view": list(v),
                        "model": name,
                        "parameter": param,
                        "macro_f1": float(f1_score(v_y, prediction, average="macro")),
                        "accuracy": float(accuracy_score(v_y, prediction)),
                    }
                )
    # Optional uniform ensemble of best 3 distinct feature families. No learned weights.
    ranking = select_rank(records)
    members = []
    seen = set()
    for i in ranking:
        key = tuple(records[i]["view"])
        if key in seen:
            continue
        seen.add(key)
        members.append(i)
        if len(members) == 3:
            break
    e_scores = np.mean([normscore(v_scores[i]) for i in members], axis=0)
    e_pred = e_scores.argmax(1)
    records.append(
        {
            "pool": "ensemble",
            "view": ["distinct views"],
            "model": "uniform normalized score ensemble",
            "parameter": members,
            "macro_f1": float(f1_score(v_y, e_pred, average="macro")),
            "accuracy": float(accuracy_score(v_y, e_pred)),
        }
    )
    selected = select_rank(records)[0]
    # Exact prior baseline: ridge with original 32/class and its historical
    # max(validation accuracy, alpha).
    tr = split == "train_base"
    basegrid = []
    for alpha in (1, 10, 100, 1000):
        est = make_pipeline(StandardScaler(), RidgeClassifier(alpha=alpha)).fit(
            arr["legacy"][tr], y[tr]
        )
        basegrid.append((est.score(arr["legacy"][val], v_y), alpha, est))
    original_val, alpha, original = max(basegrid, key=lambda r: r[:2])
    frozen = {
        "selected": selected,
        "winner": records[selected],
        "candidate_count": len(records),
        "validation_grid": records,
        "baseline_validation_alpha": alpha,
        "baseline_validation_accuracy": float(original_val),
        "audit": audit_values,
    }
    output.mkdir(parents=True, exist_ok=True)
    private.mkdir(parents=True, exist_ok=True)
    select_file = output / "validation_selection.json"
    select_file.write_text(json.dumps(frozen, indent=2, allow_nan=False) + "\n")
    digest = hashlib.sha256(select_file.read_bytes()).hexdigest()
    chosen = members if selected == len(candidates) else [selected]
    # Private local checkpoint. Never put it in public package (pickle deserialization
    # requires trusted file).
    # Save selected candidates in plain dict structures to avoid main-module pickle class reference.
    bundle = {
        "models": [{"view": candidates[i].view, "model": candidates[i].model} for i in chosen],
        "ensemble": selected == len(candidates),
        "labels": LABELS,
        "selection_sha256": digest,
    }
    path = private / "selected_models.joblib"
    joblib.dump(bundle, path, compress=3)
    restored = joblib.load(path)

    def predict(mask, stored):
        scores = []
        for x in stored["models"]:
            f = np.concatenate([arr[k][mask] for k in x["view"]], axis=1)
            z = x["model"].decision_function(f)
            scores.append(normscore(z) if stored["ensemble"] else z)
        return np.mean(scores, axis=0).argmax(1)

    bench = split == "benchmark_test"
    fresh = split == "fresh_test"
    pred = predict(bench, bundle)
    ref = original.predict(arr["legacy"][bench])
    fresh_pred = predict(fresh, bundle)
    assert np.array_equal(pred, predict(bench, restored)), "restore mismatch"
    a = ref == y[bench]
    b = pred == y[bench]
    better = int((~a & b).sum())
    worse = int((a & ~b).sum())
    p = float(binomtest(better, better + worse, 0.5).pvalue) if (better + worse) > 0 else 1.0
    result = {
        "dataset": "Speech Accent Archive (private academic, filename groups)",
        "labels": LABELS,
        "pinned_revision": "9e817a43be13d8a78f14880f5927d5b6270b11a4",
        "selection_sha256": digest,
        "audit": audit_values,
        "validation_selection": records[selected],
        "candidate_count": len(records),
        "prior_reported": {"accuracy": 20 / 72, "macro_f1": 0.27862514029180696},
        "baseline_reproduced": metrics(y[bench], ref),
        "selected_same_holdout": metrics(y[bench], pred),
        "fresh_five_label_stress": metrics(y[fresh], fresh_pred),
        "paired": {
            "newly_correct": better,
            "newly_incorrect": worse,
            "mcnemar_exact_two_sided_p": p,
        },
        "private_checkpoint_reloaded": True,
        "encoder_used_in_candidate_grid": encoder_cache is not None,
        "versions": {"numpy": np.__version__, "sklearn": sklearn_version},
        "limits": [
            (
                "Reused original 72-entry benchmark and predeclared five-label stress "
                "cohort (already measured in the acoustic fallback); Korean unavailable outside "
                "earlier 52."
                if encoder_cache is not None
                else "Reused original 72-entry benchmark, not unseen to the project; "
                "fresh stress has five covered labels (Korean unavailable outside earlier 52)."
            ),
            "All recordings are a single common read passage. Filename is a proxy for speaker; "
            "no verified speaker identity or recording-device separation.",
            "Results do not establish origin, native language, identity, proficiency, "
            "job relevance or external-corpus performance.",
            "Raw audio, embeddings, training traces tied to individual records and weights "
            "remain private.",
        ],
    }
    (output / "evaluation.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache")
    p.add_argument("output", type=Path)
    p.add_argument("private", type=Path)
    p.add_argument("--encoder-cache", type=Path)
    a = p.parse_args()
    run(a.cache, a.output, a.private, a.encoder_cache)
