"""运行 python -m molecular_descriptors.extract_descriptors 生成原始特征表。"""
import argparse
import csv
import hashlib
import json
import os
import platform
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

# 限制各子进程中的 BLAS 线程，避免并行计算 BCUT / Ipc 时过度占用 CPU。
if __name__ in ("__main__", "__mp_main__"):
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"

from rdkit import Chem, rdBase
from . import rdkit_features as rd
from .polymer_features import COMPOSITION, STRUCTURE, PATH, unit_features, cap_unit
from .ratio_features import RATIOS, ratio_features

HERE = Path(__file__).resolve().parent
DEFAULT_INPUT = HERE.parent / "polymer_common" / "prepared"
NAMES = [*rd.NAMES, *COMPOSITION, *STRUCTURE, *PATH, *RATIOS]


def feature_info():
    for n in rd.NAMES:
        yield n, "rdkit", "capped", rd.describe(n)
    for group, fields in [("composition", COMPOSITION), ("polymer", STRUCTURE), ("path", PATH)]:
        for n, desc in fields.items():
            yield n, group, "unit", desc
    for n, (a, b) in RATIOS.items():
        source = "unit" if b.startswith("unit_") else "capped"
        yield n, "ratio", source, f"{a} / {b}"


def extract(smiles):
    features, errors, notes = {}, [], []
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None or mol.GetNumHeavyAtoms() == 0 or len(Chem.GetMolFrags(mol)) != 1:
        return features, [("parse", "missing, invalid or disconnected structure")], notes, ""
    features.update(unit_features(mol))
    if not features["has_backbone_path"]:
        notes.append("no_two_terminal_path")
    if features["attachment_double_bond_count"]:
        notes.append("double_cap_CH2")
    if features["attachment_bridge_count"]:
        notes.append("contract_bridge")
    capped, cap_smiles = None, ""
    try:
        capped = cap_unit(mol)
        cap_smiles = Chem.MolToSmiles(capped)
    except (ValueError, RuntimeError) as exc:
        errors.append(("cap", str(exc)))
    if capped is not None:
        values, failures = rd.capped_features(capped)
        features.update(values)
        errors.extend(failures)
    features.update(ratio_features(features, capped))
    return features, errors, notes, cap_smiles


def write_table(path, columns, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)


def process(split, source, out, pool, errors, special):
    with source.open(encoding="utf-8-sig", newline="") as stream:
        records = [(r["id"], r["canonical_smiles"]) for r in csv.DictReader(stream)]
    if not records or len(set(i for i, _ in records)) != len(records) or any(not i for i, _ in records):
        raise ValueError(f"{source}: empty data or invalid IDs")
    smiles = [s for _, s in records]
    results = pool.map(extract, smiles, chunksize=24) if pool else map(extract, smiles)
    def rows():
        for idx, ((ident, original), (vals, failures, notes, capped)) in enumerate(zip(records, results, strict=True), 1):
            errors.extend((split, ident, k, msg) for k, msg in failures)
            if notes:
                special.append((split, ident, "|".join(notes), original, capped))
            if idx % 1000 == 0 or idx == len(records):
                print(f"{split} {idx}/{len(records)}", flush=True)
            yield [ident, *(vals.get(n) for n in NAMES)]
    write_table(out / f"{split}_descriptors.csv", ["id", *NAMES], rows())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=HERE / "outputs")
    parser.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 1))
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    out = args.output_dir
    out.mkdir(exist_ok=True, parents=True)
    info = list(feature_info())
    if [r[0] for r in info] != NAMES or len(NAMES) != len(set(NAMES)):
        raise ValueError("inconsistent feature definitions")
    write_table(out / "feature_info.csv", ["feature", "group", "source", "description"], info)
    print(f"{len(NAMES)} features, {args.workers} workers", flush=True)
    errors, special = [], []
    paths = {s: args.input_dir / f"{s}_clean.csv" for s in ("train", "test")}
    from contextlib import nullcontext
    with (ProcessPoolExecutor(args.workers) if args.workers > 1 else nullcontext()) as pool:
        for split, source in paths.items():
            process(split, source, out, pool, errors, special)
    write_table(out / "extraction_errors.csv", ["split", "id", "feature_or_stage", "reason"], errors)
    write_table(out / "special_structures.csv", ["split", "id", "handling", "canonical_smiles", "capped_smiles"], special)
    from .feature_analysis import analyze
    summary = analyze(paths, out, NAMES)
    summary.update(python=platform.python_version(), rdkit=rdBase.rdkitVersion,
                   input_sha256={s: hashlib.sha256(p.read_bytes()).hexdigest() for s, p in paths.items()},
                   feature_count=len(NAMES), special_rows=len(special), error_entries=len(errors))
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
