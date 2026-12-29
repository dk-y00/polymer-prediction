#!/usr/bin/env python3
"""
离线推理（无网络）：加载训练时 --save-models 保存的折模型，对任意 test.csv 生成预测。

用法（评测环境无网络）：
    python deep_route/infer_smiles_bert.py \
        --models results/deep_v1/models \
        --prepared polymer_common/prepared \
        --test /kaggle/input/neurips-open-polymer-prediction-2025/test.csv \
        --out results/deep_v1_infer --tta 8

说明：
- 只读取本地文件（models/backbone 的 config+tokenizer、fold*.pt、prepared 的 train_clean.csv），
  不会访问 HuggingFace。
- 预测逻辑与训练脚本一致：随机 SMILES 候选 + TTA 中位数；各折预测取平均。
- 解析失败的行用训练集中位数兜底。
- 输出 out/test_predictions.csv（id + 5 个性质），再用 polymer_common submission 生成 submission.csv。
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True, help="含 backbone/ 和 fold*.pt 的目录")
    ap.add_argument("--prepared", default=None, help="团队 prepared 目录（找 train_clean.csv 和默认 test_clean.csv）")
    ap.add_argument("--test", default=None, help="test.csv（原始 id,SMILES 或 test_clean.csv）；默认 prepared/test_clean.csv")
    ap.add_argument("--out", default="results/deep_infer")
    ap.add_argument("--tta", type=int, default=8)
    ap.add_argument("--aug-pool", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--max-len", type=int, default=192)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default=None, help="cuda / cpu，默认自动")
    args = ap.parse_args()

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    import torch
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    from train_smiles_bert import (
        TARGETS,
        SmilesRegressor,
        build_smiles_pool,
        find_prepared,
        load_prepared,
        load_test_df,
        predict_std,
    )

    models_dir = Path(args.models)
    backbone_dir = models_dir / "backbone"
    fold_files = sorted(models_dir.glob("fold*.pt"))
    if not backbone_dir.exists() or not fold_files:
        raise FileNotFoundError(
            f"{models_dir} 下缺少 backbone/ 或 fold*.pt；训练时请加 --save-models <同一目录>"
        )
    print("models:", models_dir, " folds:", [p.name for p in fold_files])

    prepared = find_prepared(args.prepared)
    train_df, manifest, ranges = load_prepared(prepared)
    test_path = Path(args.test) if args.test else (prepared / "test_clean.csv")
    test_df = load_test_df(test_path)
    print("prepared:", prepared, " test:", test_path, " rows:", len(test_df))

    tokenizer = AutoTokenizer.from_pretrained(str(backbone_dir), use_fast=True, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    config = AutoConfig.from_pretrained(str(backbone_dir), local_files_only=True)

    device = torch.device(args.device) if args.device else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    amp_dtype = torch.float16 if device.type == "cuda" else None
    print("device:", device)

    # 与训练时同一套随机 SMILES 池（seed+1），保证结果可复现
    pools = build_smiles_pool(test_df["canonical_smiles"].tolist(), args.aug_pool, args.seed + 1)

    fold_preds = []
    for fp in fold_files:
        ckpt = torch.load(fp, map_location="cpu", weights_only=False)
        state = {k: v.float() for k, v in ckpt["state_dict"].items()}
        model = SmilesRegressor(AutoModel.from_config(config))
        model.load_state_dict(state)
        model.to(device)
        model.eval()
        pred_std = predict_std(
            model, tokenizer, pools, range(len(test_df)), args.batch_size, args.max_len,
            args.tta, device, amp_dtype,
        )
        mean = np.asarray(ckpt["mean"], dtype=np.float64)
        std = np.asarray(ckpt["std"], dtype=np.float64)
        fold_preds.append(pred_std * std + mean)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print("done", fp.name)

    final = np.mean(np.stack(fold_preds, axis=0), axis=0)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    test_out = pd.DataFrame({"id": test_df["id"].values})
    for i, t in enumerate(TARGETS):
        test_out[t] = final[:, i]

    medians = train_df[list(TARGETS)].median()
    bad = (test_df["parse_status"].astype(str).values != "ok") | ~np.isfinite(final).all(axis=1)
    if bad.any():
        print(f"fallback to train median for {int(bad.sum())} rows")
        for t in TARGETS:
            test_out.loc[bad, t] = float(medians[t])
    test_out = test_out.fillna(medians.to_dict())

    pred_path = out_dir / "test_predictions.csv"
    test_out.to_csv(pred_path, index=False)
    print("saved:", pred_path, " rows:", len(test_out))


if __name__ == "__main__":
    main()
