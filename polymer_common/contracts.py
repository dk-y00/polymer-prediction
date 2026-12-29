import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import OOF_COLUMNS, SUBMISSION_COLUMNS, TARGETS


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require_columns(frame, columns, name, *, exact=False):
    missing = sorted(set(columns) - set(frame.columns))
    extra = sorted(set(frame.columns) - set(columns)) if exact else []
    if missing or extra:
        raise ValueError(f"{name} schema mismatch: missing={missing}, extra={extra}")


def read_csv(path, columns, *, exact=False):
    path = Path(path)
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle, strict=True)
        header = next(reader, [])
        if len(header) != len(set(header)):
            raise ValueError(f"{path} has duplicate column names")
        rows = []
        for row in reader:
            if not row:
                continue
            if len(row) != len(header):
                raise ValueError(f"{path} has a wrong field count on line {reader.line_num}")
            rows.append(row)
    frame = pd.DataFrame(rows, columns=header, dtype="string")
    require_columns(frame, columns, str(path), exact=exact)
    if frame.empty:
        raise ValueError(f"{path} has no data rows")
    if "id" in frame:
        ids = frame["id"]
        if ids.eq("").any() or ids.ne(ids.str.strip()).any():
            raise ValueError(f"{path} contains blank IDs or IDs with outer whitespace")
        if ids.duplicated().any():
            raise ValueError(f"{path} contains duplicate IDs: {ids[ids.duplicated()].head().tolist()}")
    return frame


def numeric_targets(frame, name, *, allow_missing):
    numeric = pd.DataFrame(index=frame.index)
    for target in TARGETS:
        values = frame[target].astype("string").str.strip()
        missing = values.isna() | values.str.lower().isin({"", "na", "nan", "null", "n/a"})
        # Mask known missing markers explicitly; everything else must be a finite number.
        numbers = pd.to_numeric(values.mask(missing), errors="coerce").astype(float)
        bad = ~missing & ~np.isfinite(numbers)
        if not allow_missing:
            bad |= missing
        if bad.any():
            ids = frame.loc[bad, "id"].head().tolist()
            raise ValueError(f"{name} has missing or non-finite {target} values at IDs {ids}")
        numeric[target] = numbers
    return numeric


def align_ids(frame, expected_ids, name):
    indexed = frame.set_index("id", verify_integrity=True)
    expected = pd.Index(expected_ids, name="id")
    missing = expected.difference(indexed.index)
    extra = indexed.index.difference(expected)
    if len(missing) or len(extra):
        raise ValueError(
            f"{name} IDs mismatch: {len(missing)} missing {missing[:5].tolist()}, "
            f"{len(extra)} extra {extra[:5].tolist()}"
        )
    return indexed.loc[expected].reset_index()


def read_predictions(path, expected_ids, *, oof=False):
    columns = OOF_COLUMNS if oof else SUBMISSION_COLUMNS
    frame = read_csv(path, columns, exact=True)
    frame = align_ids(frame, expected_ids, str(path))
    values = numeric_targets(frame, str(path), allow_missing=False)
    return frame.drop(columns=list(TARGETS)).join(values).loc[:, list(columns)]


def fold_numbers(values, name):
    if not values.str.fullmatch(r"0|[1-9][0-9]*").all():
        raise ValueError(f"{name} fold values must be nonnegative integers")
    return values.astype(int)


def ensure_distinct_output(output, *inputs):
    if any(Path(output).resolve() == Path(path).resolve() for path in inputs):
        raise ValueError(f"Output would overwrite an input: {output}")


def write_csv(frame, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8", lineterminator="\n")


def write_json(content, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def make_submission(test_path, prediction_path, output):
    ensure_distinct_output(output, test_path, prediction_path)
    test = read_csv(test_path, ("id", "SMILES"))
    ordered = read_predictions(prediction_path, test["id"])
    write_csv(ordered, output)
    return len(ordered)
