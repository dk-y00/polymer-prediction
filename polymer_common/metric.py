import json
from pathlib import Path

import numpy as np

from . import TARGETS
from .contracts import align_ids, file_sha256, fold_numbers, numeric_targets, read_csv, read_predictions


def target_ranges(training_labels):
    ranges = training_labels.loc[:, list(TARGETS)].max() - training_labels.loc[:, list(TARGETS)].min()
    undefined = ranges.index[~np.isfinite(ranges) | ranges.le(0)].tolist()
    if undefined:
        raise ValueError(f"Training label ranges must be positive and finite for {undefined}")
    return {target: float(ranges[target]) for target in TARGETS}


def score_arrays(y_true, y_pred, ranges):
    """Score arrays in TARGETS order using the organizer's report, equations 1 and 2."""
    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    if y_true.shape != y_pred.shape or y_true.ndim != 2 or y_true.shape[1] != len(TARGETS) or not len(y_true):
        raise ValueError("Truth and predictions must have the same nonempty (n_samples, 5) shape")
    if np.isinf(y_true).any() or not np.isfinite(y_pred).all():
        raise ValueError("True labels may be missing, but predictions and observed labels must be finite")
    if not isinstance(ranges, dict) or set(ranges) != set(TARGETS):
        raise ValueError("Reference ranges must contain exactly the five targets")
    reference = np.array([ranges[target] for target in TARGETS], dtype=float)
    if not np.isfinite(reference).all() or np.any(reference <= 0):
        raise ValueError("Reference ranges must be positive and finite")

    observed = ~np.isnan(y_true)
    counts = observed.sum(axis=0)
    present = counts > 0
    if not present.any():
        raise ValueError("No observed labels to score")
    inverse_roots = np.zeros(len(TARGETS), dtype=float)
    inverse_roots[present] = 1.0 / np.sqrt(counts[present])
    weights = len(TARGETS) * inverse_roots / (inverse_roots.sum() * reference)
    errors = np.nansum(np.abs(y_true - y_pred), axis=0)
    contributions = errors * weights / len(y_true)
    if not np.isfinite(contributions).all():
        raise ValueError("Absolute errors overflowed the score")
    return {
        "rows": len(y_true),
        "wmae": float(contributions.sum()),
        "targets": {
            target: {"n": int(counts[i]), "mae": float(errors[i] / counts[i]) if present[i] else None,
                     "range": float(reference[i]), "weight": float(weights[i]),
                     "wmae_contribution": float(contributions[i])}
            for i, target in enumerate(TARGETS)
        },
    }


def score_oof(prepared_dir, prediction_path):
    prepared_dir = Path(prepared_dir)
    manifest = json.loads((prepared_dir / "manifest.json").read_text(encoding="utf-8"))
    for filename in ("train_clean.csv", "folds.csv"):
        if file_sha256(prepared_dir / filename) != manifest["artifact_sha256"][filename]:
            raise ValueError(f"{filename} differs from the version recorded in manifest.json")
    clean_path = prepared_dir / "train_clean.csv"
    clean = read_csv(clean_path, ("id", "fold", "group_id", *TARGETS))
    folds = read_csv(prepared_dir / "folds.csv", ("id", "fold", "group_id"), exact=True)
    folds = align_ids(folds, clean["id"], "folds.csv")
    if not folds[["fold", "group_id"]].equals(clean[["fold", "group_id"]]):
        raise ValueError("train_clean.csv and folds.csv disagree on group or fold assignment")
    if folds["group_id"].eq("").any() or folds.groupby("group_id")["fold"].nunique().gt(1).any():
        raise ValueError("folds.csv has an empty group or a group spanning multiple folds")
    ranges = manifest["metric_reference_ranges"]
    expected_folds = fold_numbers(folds["fold"], "folds.csv")
    if set(expected_folds) != set(range(manifest["n_splits"])) or len(clean) != manifest["kept_rows"]:
        raise ValueError("Prepared data and manifest disagree on folds or row count")
    pred = read_predictions(prediction_path, clean["id"], oof=True)
    predicted_folds = fold_numbers(pred["fold"], str(prediction_path))
    differs = predicted_folds.ne(expected_folds)
    if differs.any():
        raise ValueError(f"OOF fold mismatch at IDs {pred.loc[differs, 'id'].head().tolist()}")

    truth = numeric_targets(clean, str(clean_path), allow_missing=True).to_numpy()
    predicted = pred.loc[:, list(TARGETS)].to_numpy(dtype=float)
    pooled = score_arrays(truth, predicted, ranges)
    fold_scores = []
    for fold in sorted(expected_folds.unique()):
        mask = expected_folds.eq(fold).to_numpy()
        fold_scores.append({"fold": int(fold), **score_arrays(truth[mask], predicted[mask], ranges)})
    return {
        "training_input_sha256": manifest["input_sha256"],
        "pooled": pooled,
        "folds": fold_scores,
        "fold_wmae_mean": float(np.mean([result["wmae"] for result in fold_scores])),
        "fold_wmae_sample_std": float(np.std([result["wmae"] for result in fold_scores], ddof=1)),
    }
