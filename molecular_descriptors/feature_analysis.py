"""只做质量核验，不对全量样本拟合预处理器或筛选特征。"""
import numpy as np
import pandas as pd


def analyze(paths, out, names):
    summary = {"numpy": np.__version__, "pandas": pd.__version__}
    for split, source in paths.items():
        ref = pd.read_csv(source, dtype={"id": str}, usecols=["id", "attachment_count"])
        table = pd.read_csv(out / f"{split}_descriptors.csv", dtype={"id": str})
        if list(table) != ["id", *names] or not ref.id.equals(table.id):
            raise ValueError(f"{split}: ID order or schema mismatch")
        x = table.drop(columns="id")
        if np.isinf(x.to_numpy(dtype=float)).any():
            raise ValueError(f"{split}: infinite descriptor")
        mask = ref.attachment_count.notna()
        if not x.attachment_count[mask].eq(ref.attachment_count[mask]).all():
            raise ValueError(f"{split}: attachment count mismatch")
        missing = x.isna()
        summary[split] = dict(rows=len(x), missing_cells=int(missing.sum().sum()),
                              rows_with_missing=int(missing.any(axis=1).sum()),
                              empty_rows=int(missing.all(axis=1).sum()))
        if split == "train":
            stats = x.describe().T
            stats["n_unique"] = x.nunique()
            stats["missing_count"] = missing.sum()
            stats["missing_fraction"] = missing.mean()
            stats["is_constant"] = stats.n_unique == 1
            stats.to_csv(out / "feature_statistics.csv", index_label="feature", encoding="utf-8-sig")
            summary[split].update(constant_features=int(stats.is_constant.sum()),
                                  empty_features=int(stats.n_unique.eq(0).sum()))
    return summary
