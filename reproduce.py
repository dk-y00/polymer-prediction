"""复现三条路线与按物性融合的最终版本。所有数据与预测保留在运行环境中。"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from polymer_common import TARGETS
from polymer_common.contracts import read_predictions, read_csv, write_json, make_submission
from polymer_common.metric import score_oof

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "neurips-open-polymer-prediction-2025"
PREPARED = ROOT / "polymer_common/prepared"
CONFIG = json.loads((ROOT / "ensemble_config.json").read_text(encoding="utf-8"))


def descriptors(train, test, out, oof, reference_config=None, train_features=None):
    import lightgbm as lgb
    from molecular_descriptors.extract_descriptors import extract
    from rdkit import rdBase

    specs = CONFIG["descriptors"]
    wanted = list(dict.fromkeys(f for spec in specs.values() for f in spec["features"]))
    # 直接按原团队定义计算特征，避免发布按训练 ID 存储的 AvgIpc 查找表。
    if train_features is None:
        with rdBase.BlockLogs():
            rows = [extract(s)[0] for s in train.canonical_smiles]
        matrix = pd.DataFrame(rows, columns=wanted, dtype=float)
    else:
        table = pd.read_csv(train_features, dtype={"id": str}, float_precision="round_trip")
        matrix = table.set_index("id", verify_integrity=True).loc[train.id, wanted].reset_index(drop=True)
    if not oof:
        with rdBase.BlockLogs():
            rows = [extract(s)[0] for s in test.canonical_smiles]
        matrix = pd.concat([matrix, pd.DataFrame(rows, columns=wanted, dtype=float)], ignore_index=True)
    matrix = matrix.replace([np.inf, -np.inf], np.nan)
    if reference_config is not None:
        # 仅在本地使用原始任务中保存的修正表，降低不同数值库对 AvgIpc 的影响。
        original = json.loads(reference_config.read_text(encoding="utf-8"))
        if original["descriptors"] != specs:
            raise ValueError("描述符配置版本不匹配")
        overrides = train.id.map(original["avg_ipc"])
        known = overrides.notna()
        if known.sum() != len(original["avg_ipc"]):
            raise ValueError("AvgIpc 修正表与训练样本不匹配")
        matrix.loc[known.index[known], "AvgIpc"] = overrides[known].to_numpy()
    if "Ipc" in matrix:
        matrix["Ipc"] = np.log1p(matrix.Ipc)
    output = train[["id", "fold"]].copy() if oof else test[["id"]].copy()
    for target in TARGETS:
        spec = specs[target]
        features = matrix[spec["features"]].to_numpy()
        x, xt = features[:len(train)], features[len(train):]
        y = train[target].to_numpy(dtype=float)
        held_out = np.full(len(train), np.nan)
        predictions = []
        for fold in sorted(train.fold.unique()):
            valid = train.fold.to_numpy() == fold
            fit = ~valid & np.isfinite(y)
            model = lgb.train(spec["params"], lgb.Dataset(x[fit], label=y[fit]),
                              num_boost_round=spec["rounds"])
            if oof:
                held_out[valid] = model.predict(x[valid], num_threads=1)
            else:
                predictions.append(model.predict(xt, num_threads=1))
        output[target] = held_out if oof else np.mean(predictions, axis=0)
        print("Descriptor", target, flush=True)
    path = out / ("descriptor_oof.csv" if oof else "descriptor.csv")
    output.to_csv(path, index=False)
    return path


def calibrate_tg(tg):
    sigma = tg.std(ddof=1) if len(tg) > 1 else 0.0
    return tg + CONFIG["tg_std_multiplier"] * sigma


def fuse(deep, fingerprint, descriptor, calibrate=True):
    result = deep.copy()
    if calibrate:
        result["Tg"] = calibrate_tg(deep.Tg)
    for target, weight in CONFIG["fingerprint_weights"].items():
        result[target] = weight * fingerprint[target] + (1 - weight) * descriptor[target]
    return result


def evaluate(out, deep_path):
    reference = read_csv(PREPARED / "train_clean.csv", ("id", "fold"))
    files = {"deep_raw": deep_path, "fingerprint_v5": out / "fingerprint_v5_oof.csv",
             "descriptor": out / "descriptor_oof.csv"}
    scores = {name: score_oof(PREPARED, path) for name, path in files.items()}
    inputs = [read_predictions(path, reference.id, oof=True) for path in files.values()]
    for name, calibrated in (("ensemble_raw_tg", False), ("ensemble_v2", True)):
        path = out / f"{name}_oof.csv"
        fuse(*inputs, calibrate=calibrated).to_csv(path, index=False)
        scores[name] = score_oof(PREPARED, path)
    write_json({"scores": scores}, out / "ensemble_metrics.json")
    for name, score in scores.items():
        print(f"{name} pooled.wmae = {score['pooled']['wmae']:.8f}")


def predict(args):
    out = args.out.resolve()
    test = DATA / "test.csv"
    ids = read_csv(test, ("id", "SMILES")).id
    if args.route in ("deep", "all"):
        models = args.models.resolve()
        for file in [*(f"fold{i}.pt" for i in range(5)), "backbone/config.json",
                     "backbone/tokenizer.json", "backbone/tokenizer_config.json"]:
            if not (models / file).is_file():
                raise FileNotFoundError(models / file)
        subprocess.run([sys.executable, str(ROOT / "deep_route/infer_smiles_bert.py"),
                        "--models", str(models), "--prepared", str(PREPARED), "--test", str(test),
                        "--out", str(out / "deep"), "--max-len", "192", "--tta", "8",
                        "--aug-pool", "12", "--batch-size", "32", "--seed", "42"], check=True)
        deep = read_predictions(out / "deep/test_predictions.csv", ids)
        deep["Tg"] = calibrate_tg(deep.Tg)
        deep.to_csv(out / "deep_calibrated.csv", index=False)
    if args.route in ("descriptor", "all"):
        train = pd.read_csv(PREPARED / "train_clean.csv", dtype={"id": str}, float_precision="round_trip")
        preview = pd.read_csv(PREPARED / "test_clean.csv", dtype={"id": str})
        descriptors(train, preview, out, False, args.reference_config, args.train_features)
    if args.route in ("fingerprint", "all"):
        from kaggle_polymer_fingerprint_v5_zh import run_submission
        run_submission(DATA, out / "fingerprint.csv", jobs=args.jobs)
    if args.route in ("all", "blend"):
        tables = [read_predictions(out / name, ids) for name in
                  ("deep_calibrated.csv", "fingerprint.csv", "descriptor.csv")]
        candidate = out / "ensemble.csv"
        fuse(*tables, calibrate=False).to_csv(candidate, index=False)
        count = make_submission(test, candidate, out / "submission.csv")
        print("Validated submission rows", count)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("route", choices=["descriptor-oof", "oof", "deep", "descriptor",
                                          "fingerprint", "all", "blend"])
    parser.add_argument("--out", type=Path)
    parser.add_argument("--models", type=Path, default=ROOT / "results/deep/models")
    parser.add_argument("--deep-oof", type=Path, default=ROOT / "results/deep/oof.csv")
    parser.add_argument("--reference-config", type=Path, help="本地原始 ensemble_config.json，含 AvgIpc 修正值")
    parser.add_argument("--train-features", type=Path, help="本地原始训练描述符表 train_descriptors.csv")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if args.out is None:
        args.out = ROOT / "results" / ("oof" if args.route in ("oof", "descriptor-oof") else "inference")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.route == "descriptor-oof":
        train = pd.read_csv(PREPARED / "train_clean.csv", dtype={"id": str}, float_precision="round_trip")
        result = descriptors(train, None, args.out, True, args.reference_config, args.train_features)
        print("Descriptor pooled.wmae", score_oof(PREPARED, result)["pooled"]["wmae"])
    elif args.route == "oof":
        evaluate(args.out, args.deep_oof)
    else:
        predict(args)


if __name__ == "__main__":
    main()
