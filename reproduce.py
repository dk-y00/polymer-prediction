"""复现聚合物五项物性预测 V3。三路逐项融合后统一校准 Tg。"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from polymer_common import TARGETS
from polymer_common.contracts import (
    fold_numbers, make_submission, numeric_targets, read_csv, read_predictions, write_json,
)
from polymer_common.metric import score_oof

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "neurips-open-polymer-prediction-2025"
PREPARED = ROOT / "polymer_common/prepared"
CONFIG = json.loads((ROOT / "ensemble_config.json").read_text(encoding="utf-8"))
ROUTES = ("deep", "fingerprint", "descriptor")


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


def fuse_v2(deep, fingerprint, descriptor, calibrate=True):
    """保留原 V2 作为对照。"""
    result = deep.copy()
    if calibrate:
        result["Tg"] = calibrate_tg(deep.Tg)
    for target, weight in CONFIG["fingerprint_weights"].items():
        result[target] = weight * fingerprint[target] + (1 - weight) * descriptor[target]
    return result


def v3_weights():
    config = CONFIG["v3_weights"]
    if set(config) != set(TARGETS) or any(set(row) != set(ROUTES) for row in config.values()):
        raise ValueError("V3 需要为每项物性配置三条路线的权重")
    weights = np.array([[config[t][route] for route in ROUTES] for t in TARGETS], dtype=float)
    if not np.isfinite(weights).all() or (weights <= 0).any() or not np.allclose(weights.sum(axis=1), 1):
        raise ValueError("三路权重必须为正，且各物性的权重和为 1")
    return weights


def fuse(deep, fingerprint, descriptor, calibrate=True):
    """复现提交时的固定权重。指纹脚本输出的 Tg 已经过线性修正。"""
    fingerprint = fingerprint.copy()
    fingerprint["Tg"] = (fingerprint.Tg + 0.5245597837709521) / 1.0975
    result = deep.copy()
    for target, (wd, wf, ws) in zip(TARGETS, v3_weights()):
        result[target] = wd * deep[target] + wf * fingerprint[target] + ws * descriptor[target]
    if calibrate:
        result["Tg"] = calibrate_tg(result.Tg)
    return result


def fit_weights(predictions, truth):
    """每项物性独立搜索 171 组正权重，按有标签样本的 MAE 择优。"""
    choices = np.array([
        (d, f, 20 - d - f) for d in range(1, 19) for f in range(1, 20 - d)
    ]) / 20
    weights = []
    for index, values in enumerate(truth.T):
        observed = np.isfinite(values)
        if not observed.any():
            raise ValueError(f"缺少 {TARGETS[index]} 的训练标签")
        errors = predictions[observed, index] @ choices.T - values[observed, None]
        weights.append(choices[np.abs(errors).mean(axis=0).argmin()])
    return np.array(weights)


def cross_fit(reference, inputs):
    """用其余四折选择融合权重，留出一折评估。三条路线均使用原始 OOF。"""
    truth = numeric_targets(reference, "train_clean.csv", allow_missing=True).to_numpy()
    folds = fold_numbers(reference.fold, "train_clean.csv").to_numpy()
    predictions = np.stack([frame[list(TARGETS)].to_numpy() for frame in inputs], axis=-1)
    result = reference[["id", "fold"]].copy()
    blended = np.empty_like(truth)
    fold_weights = {}
    for fold in np.unique(folds):
        valid = folds == fold
        weights = fit_weights(predictions[~valid], truth[~valid])
        fold_weights[str(fold)] = dict(zip(TARGETS, weights.tolist()))
        blended[valid] = (predictions[valid] * weights).sum(axis=2)
    result[list(TARGETS)] = blended
    full_weights = fit_weights(predictions, truth)
    return result, {"routes": list(ROUTES), "folds": fold_weights,
                    "full_oof": dict(zip(TARGETS, full_weights.tolist()))}


def evaluate(out, deep_path):
    reference = read_csv(PREPARED / "train_clean.csv", ("id", "fold", *TARGETS))
    files = {"deep_raw": deep_path, "fingerprint_v5": out / "fingerprint_v5_oof.csv",
             "descriptor": out / "descriptor_oof.csv",
             "fingerprint_v5_raw": out / "fingerprint_v5_raw_oof.csv"}
    scores = {name: score_oof(PREPARED, path) for name, path in files.items()}
    inputs = {name: read_predictions(path, reference.id, oof=True) for name, path in files.items()}
    v2 = [inputs[name] for name in ("deep_raw", "fingerprint_v5", "descriptor")]
    for name, calibrated in (("ensemble_raw_tg", False), ("ensemble_v2", True)):
        path = out / f"{name}_oof.csv"
        fuse_v2(*v2, calibrate=calibrated).to_csv(path, index=False)
        scores[name] = score_oof(PREPARED, path)
    v3 = [inputs[name] for name in ("deep_raw", "fingerprint_v5_raw", "descriptor")]
    raw, weights = cross_fit(reference, v3)
    calibrated = raw.copy()
    calibrated["Tg"] = calibrate_tg(raw.Tg)
    for name, frame in (("ensemble_v3_raw_tg", raw), ("ensemble_v3", calibrated)):
        path = out / f"{name}_oof.csv"
        frame.to_csv(path, index=False)
        scores[name] = score_oof(PREPARED, path)
    write_json({"scores": scores, "v3_weights": weights}, out / "ensemble_metrics.json")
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
                  ("deep/test_predictions.csv", "fingerprint.csv", "descriptor.csv")]
        candidate = out / "ensemble.csv"
        fuse(*tables).to_csv(candidate, index=False)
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
