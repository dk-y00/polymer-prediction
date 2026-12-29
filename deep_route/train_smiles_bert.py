#!/usr/bin/env python3
"""
B1 深度路线 v1：SMILES Transformer 多任务回归（mask loss）

输入：polymer_common/prepared/train_clean.csv + test_clean.csv（团队公共清洗与分组五折）
模型：预训练 SMILES 文本模型（默认 CodeBERTa-small）+ 均值池化 + 5 个回归头
训练：每折一个多任务模型；缺标签用 mask 忽略；标准化参数只用本折训练数据
推断：随机 SMILES 候选 + TTA 中位数；每行都输出五项预测
输出：oof.csv（id,fold,Tg,FFV,Tc,Density,Rg）、test_predictions.csv、metrics.json

典型用法（Kaggle / 有 GPU 的机器）：
    python deep_route/train_smiles_bert.py --prepared polymer_common/prepared \
        --out results/deep_v1 --backbone huggingface/CodeBERTa-small-v1 --epochs 8

本地冒烟（CPU、极小模型）：
    python deep_route/train_smiles_bert.py --prepared polymer_common/prepared \
        --out results/smoke --backbone <tiny-model-dir> --max-train-rows 200 \
        --epochs 1 --max-len 64 --tta 2 --batch-size 16 --folds 0
"""

import argparse
import copy
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

TARGETS = ("Tg", "FFV", "Tc", "Density", "Rg")


# ---------------------------------------------------------------------------
# 基础工具
# ---------------------------------------------------------------------------
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def find_prepared(arg_dir=None) -> Path:
    candidates = [
        arg_dir,
        os.environ.get("POLYMER_PREPARED"),
        "polymer_common/prepared",
        "../polymer_common/prepared",
    ]
    for c in candidates:
        if c and (Path(c) / "train_clean.csv").exists():
            return Path(c)
    if os.path.isdir("/kaggle/input"):
        for root, _, files in os.walk("/kaggle/input"):
            if "train_clean.csv" in files and "manifest.json" in files:
                return Path(root)
    raise FileNotFoundError("找不到 prepared/train_clean.csv，请用 --prepared 指定目录")


def load_prepared(prepared_dir: Path):
    train = pd.read_csv(prepared_dir / "train_clean.csv")
    for c in (*TARGETS, "fold", "canonical_smiles"):
        if c not in train.columns:
            raise ValueError(f"train_clean.csv 缺少列 {c}")
    manifest_path = prepared_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    ranges = manifest.get("metric_reference_ranges")
    if not ranges:
        ranges = {t: float(train[t].max() - train[t].min()) for t in TARGETS}
    ranges = np.array([ranges[t] for t in TARGETS], dtype=np.float64)
    return train, manifest, ranges


def load_test_df(test_path: Path):
    """支持团队 test_clean.csv（有 canonical_smiles）或原始 test.csv（只有 id,SMILES）。"""
    df = pd.read_csv(test_path)
    if "canonical_smiles" not in df.columns:
        from rdkit import Chem, RDLogger

        RDLogger.DisableLog("rdApp.*")

        def canon_one(s):
            mol = Chem.MolFromSmiles(str(s))
            return Chem.MolToSmiles(mol) if mol is not None else None

        canon = df["SMILES"].map(canon_one)
        df["canonical_smiles"] = canon.fillna(df["SMILES"].astype(str))
        df["parse_status"] = canon.notna().map({True: "ok", False: "fail"})
    if "parse_status" not in df.columns:
        df["parse_status"] = "ok"
    return df


def metric_weights(y_true: np.ndarray, ranges: np.ndarray):
    """官方公式（用当前评估集的标签数）。"""
    observed = ~np.isnan(y_true)
    counts = observed.sum(axis=0)
    present = counts > 0
    inv = np.zeros(len(TARGETS))
    inv[present] = 1.0 / np.sqrt(counts[present])
    if inv.sum() == 0:
        return np.zeros(len(TARGETS))
    return len(TARGETS) * inv / (inv.sum() * ranges)


def wmae_score(y_true: np.ndarray, y_pred: np.ndarray, ranges: np.ndarray):
    """主办方报告式 1-2：返回总分和逐性质明细。"""
    weights = metric_weights(y_true, ranges)
    errors = np.nansum(np.abs(y_true - y_pred), axis=0)
    contributions = errors * weights / len(y_true)
    counts = (~np.isnan(y_true)).sum(axis=0)
    per_target = {}
    for i, t in enumerate(TARGETS):
        per_target[t] = {
            "n": int(counts[i]),
            "mae": float(errors[i] / counts[i]) if counts[i] else None,
            "weight": float(weights[i]),
            "wmae_contribution": float(contributions[i]),
        }
    return float(contributions.sum()), per_target


# ---------------------------------------------------------------------------
# 数据
# ---------------------------------------------------------------------------
def build_smiles_pool(canonical_smiles, n_random: int, seed: int = 42):
    """每个分子生成 canonical + n_random 个随机 SMILES（随机枚举原子顺序）。"""
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    pools = []
    bad = 0
    for smi in canonical_smiles:
        mol = Chem.MolFromSmiles(str(smi))
        variants = [str(smi)]
        if mol is not None:
            for _ in range(n_random):
                variants.append(Chem.MolToSmiles(mol, canonical=False, doRandom=True))
        else:
            bad += 1
        pools.append(variants)
    print(f"SMILES pool: {len(pools)} molecules x {n_random + 1} variants, invalid={bad}")
    return pools


class MultiTaskDataset(Dataset):
    """row_indices: 行号列表；training=True 时每个 epoch 每行采样 aug_factor 次。"""

    def __init__(self, row_indices, smiles_pool, labels_std, tokenizer, max_len, aug_factor, training):
        self.rows = list(map(int, row_indices))
        self.pool = smiles_pool
        self.labels = labels_std
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.aug_factor = aug_factor if training else 1
        self.training = training

    def __len__(self):
        return len(self.rows) * self.aug_factor

    def __getitem__(self, idx):
        row = self.rows[idx % len(self.rows)]
        variants = self.pool[row]
        smi = random.choice(variants) if (self.training and len(variants) > 1) else variants[0]
        enc = self.tokenizer(smi, truncation=True, max_length=self.max_len, padding=False)
        label = self.labels[row].astype(np.float32)
        return {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "labels": label,
            "mask": (~np.isnan(label)).astype(np.float32),
        }


def make_collate(tokenizer):
    def collate(batch):
        out = tokenizer.pad(
            {
                "input_ids": [b["input_ids"] for b in batch],
                "attention_mask": [b["attention_mask"] for b in batch],
            },
            padding=True,
            return_tensors="pt",
        )
        out["labels"] = torch.tensor(np.stack([b["labels"] for b in batch]), dtype=torch.float32)
        out["mask"] = torch.tensor(np.stack([b["mask"] for b in batch]), dtype=torch.float32)
        return out

    return collate


# ---------------------------------------------------------------------------
# 模型与损失
# ---------------------------------------------------------------------------
class SmilesRegressor(nn.Module):
    def __init__(self, backbone, dropout=0.1, head_dim=256):
        super().__init__()
        self.backbone = backbone
        hidden = backbone.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Sequential(
            nn.Linear(hidden, head_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(head_dim, len(TARGETS)),
        )

    def forward(self, input_ids, attention_mask):
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        hidden = out.last_hidden_state
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        return self.head(self.dropout(pooled))


def masked_weighted_l1(pred, labels, mask, weights):
    labels_safe = torch.nan_to_num(labels, nan=0.0)
    err = (pred - labels_safe).abs() * mask
    per_target = err.sum(dim=0) / mask.sum(dim=0).clamp(min=1.0)
    return (per_target * weights).sum()


def make_grad_scaler(device, amp_dtype):
    if device.type != "cuda" or amp_dtype is None:
        return None
    try:
        return torch.amp.GradScaler("cuda")
    except TypeError:
        return torch.cuda.amp.GradScaler()


# ---------------------------------------------------------------------------
# 推断
# ---------------------------------------------------------------------------
@torch.no_grad()
def predict_std(model, tokenizer, pools, row_indices, batch_size, max_len, tta, device, amp_dtype):
    """返回标准化空间的预测 (n, 5)；tta>1 时对不同随机 SMILES 取中位数。"""
    model.eval()
    row_indices = list(map(int, row_indices))
    n = len(row_indices)
    per_variant = []
    for t in range(max(1, tta)):
        chunks = []
        for start in range(0, n, batch_size):
            rows = row_indices[start : start + batch_size]
            smiles = [pools[r][t % len(pools[r])] for r in rows]
            enc = tokenizer(
                smiles, truncation=True, max_length=max_len, padding=True, return_tensors="pt"
            ).to(device)
            use_amp = device.type == "cuda" and amp_dtype is not None
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                out = model(enc["input_ids"], enc["attention_mask"])
            chunks.append(out.float().cpu().numpy())
        per_variant.append(np.concatenate(chunks, axis=0))
    return np.median(np.stack(per_variant, axis=0), axis=0)


# ---------------------------------------------------------------------------
# 单折训练
# ---------------------------------------------------------------------------
def train_one_fold(fold, train_df, pools_train, tokenizer, args, ranges, device, amp_dtype):
    tr_idx = np.where(train_df["fold"].values != fold)[0]
    va_idx = np.where(train_df["fold"].values == fold)[0]
    if args.max_train_rows and len(tr_idx) > args.max_train_rows:
        rng = np.random.RandomState(args.seed)
        tr_idx = rng.choice(tr_idx, args.max_train_rows, replace=False)

    raw = train_df[list(TARGETS)].to_numpy(dtype=np.float64)
    y_tr = raw[tr_idx]
    mean = np.nanmean(y_tr, axis=0)
    std = np.nanstd(y_tr, axis=0)
    std = np.where((~np.isfinite(std)) | (std < 1e-8), 1.0, std)
    labels_all = (raw - mean) / std  # NaN 保留

    # 损失权重：标准化空间里单位误差对应 std 原始误差，乘 metric 权重后与 wMAE 对齐
    counts = (~np.isnan(y_tr)).sum(axis=0)
    inv = np.zeros(len(TARGETS))
    inv[counts > 0] = 1.0 / np.sqrt(counts[counts > 0])
    if inv.sum() == 0:
        inv = np.ones(len(TARGETS))
    w_metric = len(TARGETS) * inv / (inv.sum() * ranges)
    if args.loss_weighting == "metric":
        c = w_metric * std
        c = c / np.mean(c) if np.mean(c) > 0 else np.ones(len(TARGETS))
    else:
        c = np.ones(len(TARGETS))
    weights = torch.tensor(c, dtype=torch.float32, device=device)
    print(f"[fold {fold}] train={len(tr_idx)} val={len(va_idx)} loss_weights={np.round(c, 3).tolist()}")

    train_ds = MultiTaskDataset(tr_idx, pools_train, labels_all, tokenizer, args.max_len, args.aug_factor, True)
    num_workers = args.num_workers if device.type == "cuda" else 0
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=make_collate(tokenizer),
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )

    from transformers import AutoModel

    model = SmilesRegressor(AutoModel.from_pretrained(args.backbone), dropout=args.dropout).to(device)
    if args.gradient_checkpointing and hasattr(model.backbone, "gradient_checkpointing_enable"):
        model.backbone.gradient_checkpointing_enable()
        if getattr(model.backbone.config, "use_cache", False):
            model.backbone.config.use_cache = False

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    from transformers import get_linear_schedule_with_warmup

    total_steps = max(1, len(train_loader) * args.epochs)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps
    )
    scaler = make_grad_scaler(device, amp_dtype)

    best_state, best_wmae, bad_epochs = None, float("inf"), 0
    history = []
    torch.manual_seed(args.seed + fold)
    y_val_true = raw[va_idx]
    use_amp = device.type == "cuda" and amp_dtype is not None

    for epoch in range(1, args.epochs + 1):
        start_time = time.time()
        model.train()
        running, n_batches = 0.0, 0
        for batch in train_loader:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                pred = model(batch["input_ids"], batch["attention_mask"])
                loss = masked_weighted_l1(pred, batch["labels"], batch["mask"], weights)
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            scheduler.step()
            running += float(loss.detach().cpu())
            n_batches += 1

        val_std = predict_std(model, tokenizer, pools_train, va_idx, args.batch_size, args.max_len, 1, device, amp_dtype)
        val_pred = val_std * std + mean
        wmae, per = wmae_score(y_val_true, val_pred, ranges)
        history.append({"epoch": epoch, "loss": running / max(1, n_batches), "val_wmae": wmae})
        print(
            f"[fold {fold}] epoch {epoch} loss={running / max(1, n_batches):.4f} val_wmae={wmae:.5f} "
            f"(Tg {per['Tg']['mae']:.1f}, FFV {per['FFV']['mae']:.4f}, Tc {per['Tc']['mae']:.4f}, "
            f"Density {per['Density']['mae']:.4f}, Rg {per['Rg']['mae']:.2f}) {time.time() - start_time:.0f}s"
        )
        if wmae < best_wmae - 1e-6:
            best_wmae = wmae
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f"[fold {fold}] early stop at epoch {epoch} (best {best_wmae:.5f})")
                break

    model.load_state_dict(best_state)
    model.to(device)

    if args.save_models:
        ckpt_dir = Path(args.save_models)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = ckpt_dir / f"fold{fold}.pt"
        torch.save(
            {
                "fold": fold,
                "backbone_arg": args.backbone,
                "mean": [float(x) for x in mean],
                "std": [float(x) for x in std],
                "state_dict": {k: v.detach().half().cpu() for k, v in model.state_dict().items()},
            },
            ckpt_path,
        )
        print(f"[fold {fold}] saved model: {ckpt_path}")

    oof_std = predict_std(model, tokenizer, pools_train, va_idx, args.batch_size, args.max_len, args.tta, device, amp_dtype)
    oof_pred = oof_std * std + mean
    return {
        "fold": fold,
        "model": model,
        "best_wmae": best_wmae,
        "history": history,
        "mean": mean,
        "std": std,
        "val_idx": va_idx,
        "oof": oof_pred,
    }


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepared", default=None)
    ap.add_argument("--test", default=None)
    ap.add_argument("--out", default="results/deep_v1")
    ap.add_argument("--backbone", default="huggingface/CodeBERTa-small-v1")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--max-len", type=int, default=192)
    ap.add_argument("--aug-factor", type=int, default=3)
    ap.add_argument("--aug-pool", type=int, default=12)
    ap.add_argument("--tta", type=int, default=8)
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--loss-weighting", choices=["metric", "equal"], default="metric")
    ap.add_argument("--folds", default="all")
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-fp16", action="store_true")
    ap.add_argument("--gradient-checkpointing", action="store_true")
    ap.add_argument("--max-train-rows", type=int, default=0)
    ap.add_argument("--max-test-rows", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--save-models", default=None, help="保存每个 fold 的最佳模型，供离线推理使用")
    ap.add_argument("--offline", action="store_true", help="禁止访问 HuggingFace 网络；--backbone 必须是本地目录")
    args = ap.parse_args()

    if args.offline:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    set_seed(args.seed)
    prepared_dir = find_prepared(args.prepared)
    train_df, manifest, ranges = load_prepared(prepared_dir)
    test_path = Path(args.test) if args.test else (prepared_dir / "test_clean.csv")
    test_df = load_test_df(test_path)
    if args.max_test_rows:
        test_df = test_df.head(args.max_test_rows).copy()
    print(f"prepared: {prepared_dir}, train={train_df.shape}, test={test_df.shape}")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(
        json.dumps({**vars(args), "targets": list(TARGETS)}, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.float16 if (device.type == "cuda" and not args.no_fp16) else None
    print("device:", device, "amp:", amp_dtype)

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.backbone, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if args.save_models:
        from transformers import AutoConfig

        models_dir = Path(args.save_models)
        models_dir.mkdir(parents=True, exist_ok=True)
        backbone_dir = models_dir / "backbone"
        tokenizer.save_pretrained(backbone_dir)
        AutoConfig.from_pretrained(args.backbone).save_pretrained(backbone_dir)
        print("model config/tokenizer saved to", backbone_dir)

    print("building SMILES pools ...")
    pools_train = build_smiles_pool(train_df["canonical_smiles"].tolist(), args.aug_pool, args.seed)
    pools_test = build_smiles_pool(test_df["canonical_smiles"].tolist(), args.aug_pool, args.seed + 1)

    folds = list(range(int(train_df["fold"].max()) + 1)) if args.folds == "all" else [int(x) for x in args.folds.split(",")]
    print("folds:", folds)

    oof_frames, test_preds, fold_meta = [], [], {}
    for fold in folds:
        oof_path = out_dir / f"fold{fold}_oof.csv"
        test_path_out = out_dir / f"fold{fold}_test.csv"
        meta_path = out_dir / f"fold{fold}_meta.json"
        if args.resume and oof_path.exists() and test_path_out.exists() and meta_path.exists():
            print(f"[fold {fold}] resume: skip training")
            oof_frames.append(pd.read_csv(oof_path))
            test_preds.append(pd.read_csv(test_path_out)[list(TARGETS)].to_numpy())
            fold_meta[f"fold{fold}"] = json.loads(meta_path.read_text(encoding="utf-8"))
            continue

        result = train_one_fold(fold, train_df, pools_train, tokenizer, args, ranges, device, amp_dtype)
        model, mean, std, va_idx = result["model"], result["mean"], result["std"], result["val_idx"]

        oof_frame = pd.DataFrame({"id": train_df.loc[va_idx, "id"].values, "fold": fold})
        for i, t in enumerate(TARGETS):
            oof_frame[t] = result["oof"][:, i]
        oof_frame.to_csv(oof_path, index=False)
        oof_frames.append(oof_frame)

        test_std = predict_std(
            model, tokenizer, pools_test, range(len(test_df)), args.batch_size, args.max_len,
            args.tta, device, amp_dtype,
        )
        test_pred = test_std * std + mean
        test_df_out = pd.DataFrame({"id": test_df["id"].values})
        for i, t in enumerate(TARGETS):
            test_df_out[t] = test_pred[:, i]
        test_df_out.to_csv(test_path_out, index=False)
        test_preds.append(test_pred)

        meta = {"fold": fold, "best_val_wmae": result["best_wmae"], "history": result["history"]}
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        fold_meta[f"fold{fold}"] = meta

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    oof = pd.concat(oof_frames, ignore_index=True).sort_values("id").reset_index(drop=True)
    oof.to_csv(out_dir / "oof.csv", index=False)

    test_pred_mean = (
        np.mean(np.stack(test_preds, axis=0), axis=0) if test_preds else np.zeros((len(test_df), len(TARGETS)))
    )
    test_out = pd.DataFrame({"id": test_df["id"].values})
    for i, t in enumerate(TARGETS):
        test_out[t] = test_pred_mean[:, i]
    # 解析失败的行用训练集中位数兜底（可记录的备用策略）
    medians = train_df[list(TARGETS)].median()
    bad_rows = (test_df["parse_status"].astype(str).values != "ok") | ~np.isfinite(test_pred_mean).all(axis=1)
    if bad_rows.any():
        print(f"fallback to train median for {int(bad_rows.sum())} test rows")
        for t in TARGETS:
            test_out.loc[bad_rows, t] = float(medians[t])
    test_out = test_out.fillna(medians.to_dict())
    test_out.to_csv(out_dir / "test_predictions.csv", index=False)

    if len(oof) == len(train_df):
        merged = train_df[["id", "fold", *TARGETS]].merge(
            oof, on=["id", "fold"], how="inner", suffixes=("_true", "")
        )
        y_true = merged[[f"{t}_true" for t in TARGETS]].to_numpy(dtype=np.float64)
        y_pred = merged[list(TARGETS)].to_numpy(dtype=np.float64)
        wmae, per = wmae_score(y_true, y_pred, ranges)
        (out_dir / "metrics.json").write_text(
            json.dumps({"pooled_wmae": wmae, "per_target": per, "folds": fold_meta}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"\nOOF rows={len(oof)}  pooled wMAE={wmae:.6f}")
        for t in TARGETS:
            print(f"  {t:8s} MAE={per[t]['mae']:.6g} (n={per[t]['n']})")
    else:
        print("NOTE: OOF 不是全量（只跑了部分折），跳过汇总评分")

    print("saved:", out_dir / "oof.csv", "and", out_dir / "test_predictions.csv")


if __name__ == "__main__":
    main()
