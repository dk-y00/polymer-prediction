import hashlib
from pathlib import Path

import pandas as pd
from rdkit import Chem, rdBase
from sklearn import __version__ as sklearn_version
from sklearn.model_selection import StratifiedGroupKFold

from . import OOF_COLUMNS, TARGETS
from .contracts import ensure_distinct_output, file_sha256, numeric_targets, read_csv, write_csv, write_json
from .metric import target_ranges


def annotate_structures(frame):
    params = Chem.SmilesParserParams()
    params.parseName = False
    params.allowCXSMILES = False
    annotations = []
    for smiles in frame["SMILES"]:
        stripped = smiles.strip()
        with rdBase.BlockLogs():
            mol = Chem.MolFromSmiles(stripped, params) if stripped else None
        if mol is None or not mol.GetNumAtoms():
            status = "invalid_smiles" if stripped else "missing_smiles"
            annotations.append(("", "", pd.NA, status))
            continue
        # Atom map numbers annotate the input and are not part of its identity.
        for atom in mol.GetAtoms():
            atom.SetAtomMapNum(0)
        canonical = Chem.MolToSmiles(mol, isomericSmiles=True)
        connectivity = Chem.MolToSmiles(mol, isomericSmiles=False)
        group = hashlib.sha256(connectivity.encode("utf-8")).hexdigest()
        sites = sum(atom.GetAtomicNum() == 0 for atom in mol.GetAtoms())
        annotations.append((canonical, group, sites, "ok"))
    fields = ("canonical_smiles", "group_id", "attachment_count", "parse_status")
    parsed = pd.DataFrame(annotations, index=frame.index, columns=fields)
    parsed["attachment_count"] = parsed["attachment_count"].astype("Int64")
    return frame.join(parsed)


def assign_folds(clean, n_splits, seed):
    if not 2 <= n_splits <= clean["group_id"].nunique():
        raise ValueError("The fold count must be between two and the number of structure groups")
    observed = clean[list(TARGETS)].notna()
    # Stratify by the joint label-availability pattern, pooling very rare patterns.
    patterns = observed.astype(int).astype(str).agg("".join, axis=1)
    group_counts = clean.assign(pattern=patterns).groupby("pattern")["group_id"].nunique()
    strata = patterns.where(patterns.map(group_counts) >= n_splits, "rare")
    if strata.eq("rare").sum() < n_splits:
        strata = strata.mask(strata.eq("rare"), strata.mode().iloc[0])
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = pd.Series(-1, index=clean.index, name="fold", dtype=int)
    splits = splitter.split(clean, strata, clean["group_id"])
    for fold, (_, valid_indices) in enumerate(splits):
        validation = observed.iloc[valid_indices]
        absent = validation.columns[~validation.any(axis=0)].tolist()
        if absent:
            raise ValueError(f"Fold {fold} lacks labels for {absent}. Try fewer folds or another seed.")
        folds.iloc[valid_indices] = fold
    if folds.lt(0).any() or clean.assign(fold=folds).groupby("group_id")["fold"].nunique().gt(1).any():
        raise RuntimeError("Invalid grouped cross-validation split")
    return folds


def prepare_training(train_path, out_dir, *, n_splits=5, seed=42):
    train_path, out_dir = Path(train_path), Path(out_dir)
    source = read_csv(train_path, ("id", "SMILES", *TARGETS), exact=True)
    labels = numeric_targets(source, str(train_path), allow_missing=True)
    ranges = target_ranges(labels)
    data = annotate_structures(source[["id", "SMILES"]].join(labels))
    has_label = labels.notna().any(axis=1)
    accepted = data["parse_status"].eq("ok") & has_label
    rejects = data.loc[~accepted].copy()
    rejects["reject_reason"] = rejects["parse_status"].where(rejects["parse_status"].ne("ok"), "no_labels")
    clean = data.loc[accepted].copy().sort_values("id", kind="stable").reset_index(drop=True)
    clean["fold"] = assign_folds(clean, n_splits, seed)
    fold_table = clean[["id", "fold", "group_id"]]
    training_columns = ("id", "SMILES", "canonical_smiles", "group_id", "attachment_count", "fold", *TARGETS)
    template = fold_table[["id", "fold"]].reindex(columns=list(OOF_COLUMNS), fill_value="")
    conflicting = clean.groupby("canonical_smiles")[list(TARGETS)].nunique().gt(1).sum()
    fold_summary = [
        {"fold": int(fold), "rows": len(part), "groups": int(part["group_id"].nunique()),
         "labels": {target: int(part[target].count()) for target in TARGETS}}
        for fold, part in clean.groupby("fold", sort=True)
    ]
    manifest = {
        "format_version": 1,
        "input_file": train_path.name,
        "input_sha256": file_sha256(train_path),
        "rdkit_version": rdBase.rdkitVersion,
        "sklearn_version": sklearn_version,
        "seed": seed,
        "n_splits": n_splits,
        "input_rows": len(data),
        "kept_rows": len(clean),
        "rejected_rows": len(rejects),
        "rejection_counts": {str(reason): int(count) for reason, count in rejects["reject_reason"].value_counts().items()},
        "structure_groups": int(clean["group_id"].nunique()),
        "rows_in_repeated_canonical_smiles": int(clean["canonical_smiles"].duplicated(keep=False).sum()),
        "conflicting_canonical_groups_by_target": {target: int(conflicting[target]) for target in TARGETS},
        "input_labeled_counts": {target: int(labels[target].count()) for target in TARGETS},
        "kept_labeled_counts": {target: int(clean[target].count()) for target in TARGETS},
        "metric_reference_ranges": ranges,
        "folds": fold_summary,
    }
    outputs = {
        "train_clean.csv": clean.loc[:, list(training_columns)],
        "folds.csv": fold_table,
        "train_rejected.csv": rejects,
        "oof_template.csv": template,
    }
    for filename in (*outputs, "manifest.json"):
        ensure_distinct_output(out_dir / filename, train_path)
    for filename, frame in outputs.items():
        write_csv(frame, out_dir / filename)
    manifest["artifact_sha256"] = {
        name: file_sha256(out_dir / name) for name in ("train_clean.csv", "folds.csv")
    }
    write_json(manifest, out_dir / "manifest.json")
    return manifest


def prepare_test(test_path, output):
    ensure_distinct_output(output, test_path)
    test = read_csv(test_path, ("id", "SMILES"), exact=True)
    clean = annotate_structures(test)
    write_csv(clean, output)
    return len(clean), int(clean["parse_status"].ne("ok").sum())
