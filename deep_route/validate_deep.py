#!/usr/bin/env python3
"""
深度路线验证：一条命令看 OOF 是否可信、哪里是短板、和基线差多少。

用法：
    python deep_route/validate_deep.py --prepared polymer_common/prepared \
        --oof results/deep_v1/oof.csv --json results/deep_v1/validation.json

做四件事：
1. 用团队 polymer_common 校验 OOF 格式 / ID / 折号，并算 wMAE；
2. 逐性质 MAE、每折 wMAE 与折间波动；
3. 与“训练集中位数”基线（本地 wMAE≈0.0608）对比；
4. 按分子量分箱看误差（需要 rdkit；没有就跳过），模拟 test 分子更大时的表现。
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

TARGETS = ["Tg", "FFV", "Tc", "Density", "Rg"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepared", default="polymer_common/prepared")
    ap.add_argument("--oof", required=True)
    ap.add_argument("--json", default=None)
    ap.add_argument("--bins", default="0,300,500,100000", help="分子量分箱边界")
    args = ap.parse_args()

    prepared = Path(args.prepared)
    sys.path.insert(0, str(prepared.parent.parent))
    from polymer_common.metric import score_oof, score_arrays

    result = score_oof(prepared, args.oof)
    train = pd.read_csv(prepared / "train_clean.csv")
    oof = pd.read_csv(args.oof)
    manifest = json.loads((prepared / "manifest.json").read_text(encoding="utf-8"))
    ranges = manifest["metric_reference_ranges"]

    # ---- 逐性质（本模型）----
    print("\n=== 1. 本模型 OOF（polymer_common 校验通过）===")
    pooled = result["pooled"]
    print(f"pooled wMAE = {pooled['wmae']:.6f}   (rows={pooled['rows']})")
    print(f"{'性质':<8}{'n':>7}{'MAE':>14}{'权重':>10}{'对总分贡献':>14}")
    for t in TARGETS:
        row = pooled["targets"][t]
        print(f"{t:<8}{row['n']:>7d}{row['mae']:>14.6g}{row['weight']:>10.4f}{row['wmae_contribution']:>14.6g}")

    # ---- 折间波动 ----
    fold_wmae = [f["wmae"] for f in result["folds"]]
    print("\n=== 2. 每折 wMAE ===")
    for f in result["folds"]:
        print(f"  fold {f['fold']}: wMAE={f['wmae']:.6f}")
    print(f"  折均值={result['fold_wmae_mean']:.6f}  折间标准差={result['fold_wmae_sample_std']:.6f}")

    # ---- 与中位数基线对比 ----
    truth = train[TARGETS].to_numpy(dtype=float)
    oof_idx = oof.set_index("id")
    pred = oof_idx.loc[train["id"], TARGETS].to_numpy(dtype=float)
    median_pred = np.tile(np.nanmedian(truth, axis=0), (len(train), 1))
    med = score_arrays(truth, median_pred, ranges)
    print("\n=== 3. 与中位数基线对比 ===")
    print(f"中位数基线 wMAE = {med['wmae']:.6f}")
    print(f"本模型      wMAE = {pooled['wmae']:.6f}   (降低 {med['wmae'] - pooled['wmae']:+.6f})")
    print(f"{'性质':<8}{'中位数MAE':>14}{'本模型MAE':>14}{'变化':>14}")
    for t in TARGETS:
        a = med["targets"][t]["mae"]
        b = pooled["targets"][t]["mae"]
        print(f"{t:<8}{a:>14.6g}{b:>14.6g}{b - a:>+14.6g}")

    # ---- 按分子量分箱 ----
    mw_report = None
    try:
        from rdkit import Chem, RDLogger
        from rdkit.Chem import Descriptors

        RDLogger.DisableLog("rdApp.*")
        mw = train["canonical_smiles"].map(
            lambda s: Descriptors.MolWt(Chem.MolFromSmiles(str(s))) if Chem.MolFromSmiles(str(s)) is not None else np.nan
        ).to_numpy()
        edges = [float(x) for x in args.bins.split(",")]
        labels = [f"[{edges[i]:.0f},{edges[i + 1]:.0f})" for i in range(len(edges) - 1)]
        bins = pd.cut(mw, bins=edges, labels=labels, right=False)
        print("\n=== 4. 按分子量分箱的逐性质 MAE ===")
        print("（test 样例分子量在 510–587，重点看最右一档是否明显变差）")
        header = f"{'MW区间':<14}{'n':>6}" + "".join(f"{t:>12}" for t in TARGETS)
        print(header)
        mw_report = {}
        for lab in labels:
            mask = np.asarray(bins == lab)   # pd.cut 返回 Categorical，没有 .to_numpy()
            row = {"n": int(mask.sum())}
            parts = [f"{lab:<14}{int(mask.sum()):>6d}"]
            for j, t in enumerate(TARGETS):
                obs = mask & ~np.isnan(truth[:, j])
                if obs.sum() == 0:
                    row[t] = None
                    parts.append(f"{'—':>12}")
                else:
                    e = float(np.mean(np.abs(truth[obs, j] - pred[obs, j])))
                    row[t] = e
                    parts.append(f"{e:>12.6g}")
            print("".join(parts))
            mw_report[lab] = row
    except ImportError:
        print("\n=== 4. 按分子量分箱 ===")
        print("未安装 rdkit，跳过分子量分箱（Kaggle/训练环境里装好 rdkit 后会自动执行）")

    # ---- 保存 ----
    if args.json:
        out = {"score": result, "median_baseline": med, "mw_bins": mw_report}
        Path(args.json).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print("\nsaved:", args.json)


if __name__ == "__main__":
    main()
