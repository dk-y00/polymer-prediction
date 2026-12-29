"""按团队固定五折生成指纹 V5 的折外预测。"""
import argparse
import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd


def run(project, out, jobs):
    sys.path.insert(0, str(project))
    import kaggle_polymer_fingerprint_v5_zh as v
    from polymer_common.metric import score_oof

    prepared = project / "polymer_common/prepared"
    data = project / "neurips-open-polymer-prediction-2025"
    clean = pd.read_csv(prepared / "train_clean.csv", dtype={"id": str}).set_index("id", verify_integrity=True)
    training = v.prepare_training(data)
    supplement = training.supplement.to_numpy(bool)
    primary = training.loc[~supplement]
    if len(primary) != len(clean) or not primary.id.is_unique:
        raise ValueError("训练集 ID 与固定五折不一致")
    assignment = clean.loc[primary.id]
    groups = primary.group.map(lambda s: hashlib.sha256(s.encode("utf-8")).hexdigest())
    if not np.array_equal(assignment.group_id, groups) or not np.array_equal(assignment.canonical_smiles, primary.canonical):
        raise ValueError("结构分组不一致")
    folds = np.full(len(training), -1, dtype=int)
    folds[~supplement] = assignment.fold.to_numpy()
    predictions = pd.DataFrame(index=assignment.index, columns=v.TARGETS, dtype=float)
    predictions.insert(0, "fold", assignment.fold)
    start = perf_counter()
    print(f"Generating fingerprints for {len(training)} molecules", flush=True)
    # 所有结构特征按分子单独生成，不用标签。模型拟合和监督筛选只访问本轮训练行。
    features, valid, raw, families = v.fingerprints(training.canonical.tolist())
    if not valid.all():
        raise ValueError("存在无法生成指纹的结构")
    blocks = [v.csr_matrix(features[:, a:b], dtype=float) for a, b in zip(v.BOUNDS[:-1], v.BOUNDS[1:])]
    boost = v.hstack((v.csr_matrix(features[:, v.BOUNDS[4]:v.BOUNDS[9]], dtype=np.float32), *raw),
                     format="csr", dtype=np.float32)
    names = ("ordinary", "long", "backbone", "sidechain", "functional")
    segments = v.hstack((blocks[7], *(families[name] for name in names)), format="csr", dtype=np.float32)
    embeddings = v.hellinger_embeddings(families)
    del families
    for k in sorted(assignment.fold.unique()):
        val = np.flatnonzero(folds == k)
        groups_out = set(training.group.iloc[val])
        allowed = ~training.group.isin(groups_out).to_numpy()
        if set(training.group[allowed]) & groups_out:
            raise ValueError("发现跨折结构")
        train = training.copy()
        train.loc[~allowed, list(v.TARGETS)] = np.nan
        print(f"fold {k}: {len(val)} validation, {sum(supplement & ~allowed)} same-group supplements excluded",
              flush=True)
        for target in v.TARGETS:
            labels = train[target].to_numpy(float)
            rows, weights = v.training_rows(labels, allowed, supplement, target)
            y = labels[rows]
            if target == "Tc":
                kernel = v.predict_joint_tc(blocks, raw, embeddings, train, allowed, supplement, val)
            else:
                kernel = v.predict_kernel(blocks, raw, embeddings, rows, val, y, weights, target)
            if target == "Tg":
                model = v.ExtraTreesRegressor(n_estimators=256, max_features=.035, min_samples_leaf=5,
                                               random_state=42, n_jobs=1)
                model.fit(features[rows], y, sample_weight=weights)
                tree = model.predict(features[val])
            else:
                matrix = segments if target == "Density" else boost
                tree = v.predict_boost(matrix, rows, val, y, weights, target, jobs)
            weight = v.KERNEL_PLAN[target][-1]
            predictions.loc[training.id.iloc[val], target] = weight * kernel + (1 - weight) * tree
            print(f"fold {k} {target}: {len(rows)} train, {perf_counter()-start:.1f}s", flush=True)
        predictions.loc[assignment.fold == k].to_csv(out / f"fold{k}_raw.csv")
    for name in ("fingerprint_v5_raw", "fingerprint_v5"):
        if name == "fingerprint_v5":
            predictions["Tg"] = 1.0975 * predictions.Tg - .5245597837709521
        path = out / f"{name}_oof.csv"
        predictions.to_csv(path)
        result = score_oof(prepared, path)
        (out / f"{name}_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(name, result["pooled"]["wmae"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--out", type=Path, default=Path("results/oof"))
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    run(args.project.resolve(), args.out.resolve(), args.jobs)