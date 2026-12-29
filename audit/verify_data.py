"""Verify the frozen course dataset and optionally audit structural similarity."""
from pathlib import Path
import argparse
import hashlib
import json
import collections

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PREPARED = ROOT / "polymer_common" / "prepared"
RAW = ROOT / "neurips-open-polymer-prediction-2025"
TARGETS = ["Tg", "FFV", "Tc", "Density", "Rg"]

EXPECTED_HASHES = {
    "neurips-open-polymer-prediction-2025/train.csv": "1f79c85c785698e8c3499d99721adfe3be9660a487f137a923dd34eb7ef845e1",
    "polymer_common/prepared/train_clean.csv": "b57d041744a858515c26dfb9b69d91769cd6ef4d01e4b3c79fbdd7217b48b3d8",
    "polymer_common/prepared/folds.csv": "6fa2727a1cfa3ef8ed531e1c3644152bc6d435006d35a93fda20489e947b5674",
    "deep_route/train_smiles_bert.py": "0a6e0140892cd9baad27aae60901212b713fd68d04b76c259fe760aeb9be0bd6",
    "deep_route/infer_smiles_bert.py": "cbd420f736acbc02c948e5dc2d349b1dd7ad1c514a86eb48c24fa223fae62423",
    "polymer_common/contracts.py": "2f2e1f7a8e218fbc8190222a032aa35e093fbc52215bb1a8e03d2c375ab75ce6",
    "polymer_common/metric.py": "763970b40242999d9168ea69738441835fe0576149c338b0e10e6d912e026ac4",
    "polymer_common/prepare.py": "996c5fb13086d9bb592b3d63289037c166563d30826e3f894bf28891e9acf4c2",
}


def verify_split():
    for name, expected in EXPECTED_HASHES.items():
        actual = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"Archived file differs from the verified version: {name}")
    raw = pd.read_csv(RAW / "train.csv", dtype={"id": str})
    clean = pd.read_csv(PREPARED / "train_clean.csv", dtype={"id": str})
    folds = pd.read_csv(PREPARED / "folds.csv", dtype={"id": str})
    manifest = json.loads((PREPARED / "manifest.json").read_text(encoding="utf-8"))
    for frame in (raw, clean, folds):
        if len(frame) != manifest["kept_rows"] or not frame.id.is_unique:
            raise ValueError("Unexpected row count or duplicate IDs")
    if set(raw.id) != set(clean.id) or set(clean.id) != set(folds.id):
        raise ValueError("Raw, prepared and fold IDs disagree")
    raw = raw.set_index("id").loc[clean.id]
    aligned = clean.set_index("id")
    pd.testing.assert_frame_equal(raw[["SMILES", *TARGETS]], aligned[["SMILES", *TARGETS]], check_exact=True)
    pd.testing.assert_frame_equal(
        clean.set_index("id")[["fold", "group_id"]].sort_index(),
        folds.set_index("id")[["fold", "group_id"]].sort_index(),
    )
    if clean.groupby("group_id").fold.nunique().gt(1).any():
        raise ValueError("A structure group appears in more than one fold")
    if clean.groupby("canonical_smiles").fold.nunique().gt(1).any():
        raise ValueError("An exact canonical structure appears in more than one fold")
    for fold in sorted(clean.fold.unique()):
        tr = clean[clean.fold != fold]
        va = clean[clean.fold == fold]
        if set(tr.id) & set(va.id) or set(tr.group_id) & set(va.group_id):
            raise ValueError(f"Overlap between training and validation in fold {fold}")
        print(f"fold {fold}: train={len(tr)}, validation={len(va)}")
    test = pd.read_csv(RAW / "test.csv", dtype={"id": str})
    test_clean = pd.read_csv(PREPARED / "test_clean.csv", dtype={"id": str})
    print("Verified training rows:", len(clean), "structure groups:", clean.group_id.nunique())
    print("Preview-test ID overlap:", len(set(clean.id) & set(test.id)))
    print("Preview-test canonical overlap:", len(set(clean.canonical_smiles) & set(test_clean.canonical_smiles)))
    return clean


def audit_structure_similarity(clean):
    from rdkit import Chem, DataStructs, rdBase
    from rdkit.Chem import rdFingerprintGenerator

    mols = [Chem.MolFromSmiles(s) for s in clean.canonical_smiles]
    if any(m is None for m in mols):
        raise ValueError("Invalid prepared SMILES")
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fps = [generator.GetFingerprint(m) for m in mols]
    max_similarity = np.zeros(len(clean))
    for fold in sorted(clean.fold.unique()):
        fit = [fps[i] for i in np.flatnonzero(clean.fold.to_numpy() != fold)]
        for row in np.flatnonzero(clean.fold.to_numpy() == fold):
            max_similarity[row] = max(DataStructs.BulkTanimotoSimilarity(fps[row], fit))
    print("RDKit:", rdBase.rdkitVersion)
    for threshold in (0.95, 0.99, 1.0):
        print(f"nearest cross-fold similarity >= {threshold}: {int((max_similarity >= threshold).sum())}")
    for radius in (2, 3, 4):
        fg = rdFingerprintGenerator.GetMorganGenerator(radius=radius, includeChirality=False)
        groups = collections.defaultdict(list)
        for index, mol in enumerate(mols):
            fp = fg.GetSparseCountFingerprint(mol)
            key = tuple(sorted(fp.GetNonzeroElements().items()))
            groups[key].append(index)
        across = [group for group in groups.values() if clean.iloc[group].fold.nunique() > 1]
        print(f"radius {radius} exact count-fingerprint rows crossing folds: {sum(len(g) for g in across)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--structure-audit", action="store_true", help="Also calculate structural nearest neighbors with RDKit")
    args = parser.parse_args()
    clean = verify_split()
    if args.structure_audit:
        audit_structure_similarity(clean)


if __name__ == "__main__":
    main()
