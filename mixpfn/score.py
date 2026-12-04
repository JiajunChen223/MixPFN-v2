"""Recompute composition metrics from the paper experiment archive."""
import csv
from pathlib import Path

import numpy as np

from .packets import arrays


def metrics(y, fractions, threshold=3):
    if fractions.shape != y.shape or not np.isfinite(fractions).all():
        raise ValueError("Invalid archived predictions")
    value = np.clip(fractions, 0, 1) * 100
    residual = value - y
    true, pred = y >= threshold, value >= threshold
    overlap = (true & pred).sum(axis=0)
    relevant = true.any(axis=0)
    class_counts = true.sum(axis=0) + pred.sum(axis=0)
    union = (true | pred).sum(axis=1)
    jaccard = np.divide((true & pred).sum(axis=1), union,
                        out=np.ones(len(union)), where=union > 0)
    return {
        "mae_pp": np.abs(residual).mean(),
        "rmse_pp": np.sqrt(np.square(residual).mean()),
        "macro_f1_pct": 200 * (overlap[relevant] / class_counts[relevant]).mean(),
        "exact_match_pct": 100 * (true == pred).all(axis=1).mean(),
        "jaccard_pct": 100 * jaccard.mean(),
    }


def mean_metrics(y, estimates, threshold):
    readings = [metrics(y, pred, threshold) for pred in estimates]
    return {key: np.mean([row[key] for row in readings]) for key in readings[0]}


def evaluations(path, predictions):
    if path.stem == "white_noise":
        for snr, estimates in zip((40, 30, 20), predictions, strict=True):
            yield f"white_{snr}db", estimates
    else:
        yield path.stem, predictions[None] if predictions.ndim == 2 else predictions


def score_bundle(root, output):
    root = Path(root)
    if (root / "evidence").is_dir():
        root = root / "evidence"
    names = ("china", "mixtures325", "baschetti", "hzdr_Freiberg")
    rows = []
    omitted = []
    for name in names:
        unit = root / name
        truth = unit / "truth.npz"
        if not truth.is_file():
            if not (unit / "seed0" / "clean.npz").is_file():
                raise FileNotFoundError(unit)
            omitted.append(name)
            continue
        y = arrays(truth)["y_percent"]
        seeds = (0,) if name == "hzdr_Freiberg" else (0, 1, 2)
        for seed in seeds:
            directory = unit / f"seed{seed}"
            paths = sorted(directory.glob("*.npz"))
            if directory / "clean.npz" not in paths:
                raise FileNotFoundError(directory / "clean.npz")
            for path in paths:
                if path.stem not in {"clean", "ablation", "noise_clean", "white_noise",
                                     "lowlabel_g24", "lowlabel_g16", "lowlabel_g8"}:
                    continue
                for method, values in arrays(path).items():
                    for condition, estimates in evaluations(path, values):
                        cutoffs = (1, 3, 5) if condition == "clean" else (3,)
                        for cutoff in cutoffs:
                            summary = mean_metrics(y, estimates, cutoff)
                            rows.append(dict(dataset=name, seed=seed, condition=condition,
                                             method=method, cutoff_pct=cutoff, **summary))
    if not rows:
        raise ValueError("No reference abundance arrays to score")
    if omitted:
        print("Reference labels not supplied for:", ", ".join(omitted))
    with Path(output).open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} metric rows to {output}")
