"""纯分子指纹 V5：主侧链环境、化学 Hellinger 核和多任务指纹回归。"""

from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator as fpgen
from scipy.linalg import solve
from scipy.sparse import csr_matrix, hstack
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.kernel_ridge import KernelRidge

# 一、物性、官方补充数据及各模型配置。
TARGETS = ("Tg", "FFV", "Tc", "Density", "Rg")
SUPPLEMENTS = (("dataset1.csv", "Tc", "TC_mean"), ("dataset3.csv", "Tg", "Tg"), ("dataset4.csv", "FFV", "FFV"))
BLOCK_SIZES = (2048, 1024, 2048, 1024, 2048, 1024, 1024, 167, 1024, 2048, 1024)
BOUNDS = np.r_[0, np.cumsum(BLOCK_SIZES)]
LOCAL = (0, 1, 2, 3, 5, 7, 8)
POLYMER = (1, 2, 3, 4, 8, 9, 10)
# 指纹块、相似度、正则系数、标签变换、核幂次、核预测权重。
KERNEL_PLAN = {
    "Tg": (POLYMER, "tanimoto", .5, "identity", 1, .5),
    "FFV": (POLYMER, "hybrid", .01, "log", 1, .75),
    "Tc": (LOCAL, "normalized", .02, "log", 1, .5),
    "Density": (LOCAL, "normalized", .002, "sqrt", 1, .8),
    "Rg": (LOCAL, "cosine", .02, "log", 2, .5),
}
# 新核等权融合原核与对应的 Hellinger 指纹核；Tc 单独采用多任务核。
MIXED_KERNELS = {"FFV": "chemical", "Density": "chemical", "Rg": "split"}
JOINT_TASKS = ("Tc", "Density", "Rg")
# 指纹位数、叶子数、叶子最小样本数、迭代次数、标签变换。
BOOST_PLAN = {
    "FFV": (2048, 63, 8, 550, "log"),
    "Tc": (1024, 15, 5, 350, "log"),
    "Density": (1024, 15, 5, 400, "sqrt"),
    "Rg": (512, 7, 5, 400, "identity"),
}


# 二、规范化 SMILES，合并有真实标签的补充数据，去除补充数据的重复结构。
def canonical_structure(smiles):
    parser = Chem.SmilesParserParams()
    parser.parseName = False
    parser.allowCXSMILES = False
    with rdBase.BlockLogs():
        molecule = Chem.MolFromSmiles(str(smiles).strip(), parser)
    if molecule is None or not molecule.GetNumAtoms():
        return "", ""
    for atom in molecule.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(molecule, isomericSmiles=True), Chem.MolToSmiles(molecule, isomericSmiles=False)


def read_labels(frame, target):
    values = frame[target].astype("string").str.strip()
    missing = values.isna() | values.str.lower().isin({"", "na", "nan", "null", "n/a"})
    numbers = pd.to_numeric(values.mask(missing), errors="coerce").astype(float)
    if (~missing & ~np.isfinite(numbers)).any():
        raise ValueError(f"Invalid labels in {target}")
    return numbers


def prepare_training(data_dir):
    main = pd.read_csv(data_dir / "train.csv", dtype="string", keep_default_na=False)
    if main.id.eq("").any() or main.id.duplicated().any():
        raise ValueError("Missing or duplicate training IDs")
    main = main.sort_values("id", kind="stable").reset_index(drop=True)
    main["canonical"], main["group"] = zip(*map(canonical_structure, main.SMILES))
    for target in TARGETS:
        main[target] = read_labels(main, target)
    main["supplement"] = False
    rows = []
    for filename, target, column in SUPPLEMENTS:
        path = data_dir / "train_supplement" / filename
        if not path.is_file():
            continue
        extra = pd.read_csv(path, dtype="string", keep_default_na=False)
        if extra.empty:
            continue
        extra[column] = read_labels(extra, column)
        extra["canonical"], extra["group"] = zip(*map(canonical_structure, extra.SMILES))
        known = set(main.loc[main[target].notna(), "group"])
        extra = extra.loc[extra.group.ne("") & extra[column].notna() & ~extra.group.isin(known)]
        for group, part in extra.groupby("group", sort=True):
            row = dict(id=f"{filename}:{group}", SMILES=part.SMILES.iloc[0], canonical=part.canonical.iloc[0], group=group, supplement=True)
            row.update({name: np.nan for name in TARGETS})
            row[target] = float(part[column].median())
            rows.append(row)
    return pd.concat([main, pd.DataFrame(rows, columns=main.columns)], ignore_index=True) if rows else main


# 三、构造固定或随主链长度变化的重复串，定位中间单元的主链和侧链原子。
def repeat_context(molecule, radius=0):
    n = molecule.GetNumAtoms()
    ends = [a.GetIdx() for a in molecule.GetAtoms() if a.GetAtomicNum() == 0 and a.GetDegree() == 1]
    atoms = [a.GetIdx() for a in molecule.GetAtoms() if a.GetAtomicNum() != 0]
    if len(ends) != 2 or len(atoms) != n - 2:
        return molecule, list(range(n)), atoms, []
    left, right = ends
    path = set(Chem.GetShortestPath(molecule, left, right)) - {left, right}
    backbone = [i for i in atoms if i in path]
    side = [i for i in atoms if i not in path]
    fallback = molecule, list(range(n)), backbone or atoms, side if backbone else []
    if radius and not backbone:
        return fallback
    left_bond = molecule.GetAtomWithIdx(left).GetBonds()[0]
    right_bond = molecule.GetAtomWithIdx(right).GetBonds()[0]
    bond = left_bond.GetBondType()
    if bond != right_bond.GetBondType() or bond not in (Chem.BondType.SINGLE, Chem.BondType.DOUBLE, Chem.BondType.TRIPLE):
        return fallback
    count = max(3, 2 * int(np.ceil(radius / len(backbone))) + 1) if radius else 3
    a, b = left_bond.GetOtherAtomIdx(left), right_bond.GetOtherAtomIdx(right)
    chain = molecule
    for _ in range(count - 1):
        chain = Chem.CombineMols(chain, molecule)
    chain = Chem.RWMol(chain)
    for unit in range(count - 1):
        chain.AddBond(unit * n + b, (unit + 1) * n + a, bond)
    removed = sorted([unit * n + right for unit in range(count - 1)] + [unit * n + left for unit in range(1, count)])
    if not atoms:
        return fallback
    for index in reversed(removed):
        chain.RemoveAtom(index)
    chain = chain.GetMol()
    try:
        with rdBase.BlockLogs():
            Chem.SanitizeMol(chain)
            Chem.AssignStereochemistry(chain, cleanIt=True, force=True)
    except (ValueError, RuntimeError):
        return fallback
    center = count // 2 * n
    mapping = {i: center + i - sum(old < center + i for old in removed) for i in atoms}
    return chain, list(mapping.values()), [mapping[i] for i in backbone], [mapping[i] for i in side]


def sparse_counts(counts):
    vocabulary = {key: i for i, key in enumerate(sorted({k for row in counts for k in row}))}
    rows, cols, values = [], [], []
    for i, row in enumerate(counts):
        for key, value in row.items():
            rows.append(i)
            cols.append(vocabulary[key])
            values.append(value)
    return csr_matrix((values, (rows, cols)), shape=(len(counts), len(vocabulary)), dtype=float)


# 四、一次解析分子，提取原指纹以及未折叠的主侧链、长周期和化学环境指纹。
def fingerprints(smiles, structural=None):
    generators = (
        fpgen.GetMorganGenerator(radius=3, fpSize=2048, includeChirality=False),
        *(fpgen.GetMorganGenerator(radius=r, fpSize=s, includeChirality=True) for r, s in ((2, 1024), (3, 2048), (4, 1024))),
        fpgen.GetAtomPairGenerator(fpSize=2048, includeChirality=True),
        fpgen.GetRDKitFPGenerator(maxPath=5, fpSize=1024),
        fpgen.GetTopologicalTorsionGenerator(fpSize=1024, includeChirality=True),
    )
    functional = fpgen.GetMorganGenerator(radius=2, fpSize=1024, atomInvariantsGenerator=fpgen.GetMorganFeatureAtomInvGen())
    periodic3 = fpgen.GetMorganGenerator(radius=3, fpSize=2048, includeChirality=True)
    periodic4 = fpgen.GetMorganGenerator(radius=4, fpSize=1024, includeChirality=True)
    raw_generator = fpgen.GetMorganGenerator(radius=4, includeChirality=True)
    extra_generators = {
        "long": fpgen.GetMorganGenerator(radius=6, includeChirality=True),
        "backbone": raw_generator,
        "sidechain": raw_generator,
        "functional": fpgen.GetMorganGenerator(radius=3, atomInvariantsGenerator=fpgen.GetMorganFeatureAtomInvGen()),
        "path": fpgen.GetRDKitFPGenerator(maxPath=7),
        "pair": fpgen.GetAtomPairGenerator(includeChirality=True),
    }
    if structural is None:
        structural = np.ones(len(smiles), dtype=bool)
    x = np.zeros((len(smiles), BOUNDS[-1]), dtype=np.uint16)
    valid = np.zeros(len(smiles), dtype=bool)
    ordinary, periodic = [], []
    extra = {name: [] for name in extra_generators}
    for i, text in enumerate(smiles):
        molecule = Chem.MolFromSmiles(text) if text else None
        if molecule is None or not molecule.GetNumAtoms():
            ordinary.append({})
            periodic.append({})
            for values in extra.values():
                values.append({})
            continue
        chain, middle, backbone, sidechain = repeat_context(molecule)
        blocks = [generators[0].GetFingerprintAsNumPy(molecule), *(g.GetCountFingerprintAsNumPy(molecule) for g in generators[1:])]
        keys = np.zeros(167, dtype=np.uint8)
        DataStructs.ConvertToNumpyArray(MACCSkeys.GenMACCSKeys(molecule), keys)
        blocks.extend((keys, functional.GetCountFingerprintAsNumPy(molecule), periodic3.GetCountFingerprintAsNumPy(chain, fromAtoms=middle), periodic4.GetCountFingerprintAsNumPy(chain, fromAtoms=middle)))
        x[i] = np.minimum(np.concatenate(blocks), np.iinfo(np.uint16).max)
        ordinary.append(raw_generator.GetSparseCountFingerprint(molecule).GetNonzeroElements())
        periodic.append(raw_generator.GetSparseCountFingerprint(chain, fromAtoms=middle).GetNonzeroElements())
        # 主链较短时增加重复单元数量，保证长半径局部环境完整。
        if len(backbone) < 6:
            chain, middle, backbone, sidechain = repeat_context(molecule, radius=6)
        centers = {"long": middle, "backbone": backbone, "sidechain": sidechain, "functional": middle}
        for name, generator in extra_generators.items():
            if name in ("path", "pair"):
                fp = generator.GetSparseCountFingerprint(molecule).GetNonzeroElements()
            elif centers[name] and (structural[i] or name == "functional"):
                fp = generator.GetSparseCountFingerprint(chain, fromAtoms=centers[name]).GetNonzeroElements()
            else:
                fp = {}
            extra[name].append(fp)
        valid[i] = True
    raw = (sparse_counts(ordinary), sparse_counts(periodic))
    families = {"ordinary": raw[0], **{name: sparse_counts(values) for name, values in extra.items()}}
    return x, valid, raw, families


# 五、按目标选择真标签，补充数据按已验证权重参与训练。
def training_rows(labels, valid, supplement, target):
    observed = valid & np.isfinite(labels)
    primary = observed & ~supplement
    if not primary.any():
        raise ValueError(f"No primary labels for {target}")
    low, high = labels[primary].min(), labels[primary].max()
    margin = .1 * (high - low)
    rows = np.flatnonzero(primary | (observed & supplement & (labels >= low - margin) & (labels <= high + margin)))
    weights = np.where(supplement[rows], 1.5 if target == "Tg" else .5, 1.)
    return rows, weights


def transform_labels(y, form):
    if form == "log":
        return np.log(y)
    if form == "sqrt":
        return np.sqrt(y)
    return y


def restore_labels(y, form):
    if form == "log":
        return np.exp(y)
    if form == "sqrt":
        return np.maximum(y, 0) ** 2
    return y


# 六、归一化计数指纹，Hellinger 内积突出子结构组成比例的相似性。
def hellinger_embeddings(families):
    matrices = {}
    for name in ("ordinary", "functional", "path", "pair", "backbone", "sidechain", "long"):
        matrix = families[name].astype(float).copy()
        matrix.data = np.sqrt(matrix.data)
        norm = np.sqrt(np.asarray(matrix.multiply(matrix).sum(axis=1)).ravel())
        inverse = np.divide(1., norm, out=np.zeros_like(norm), where=norm > 0)
        # 空侧链与空侧链具有相同的结构环境，用单独的存在位表达。
        matrices[name] = hstack((matrix.multiply(inverse[:, None]), csr_matrix((norm == 0).astype(float)[:, None])), format="csr")
    groups = {"chemical": ("ordinary", "functional", "path", "pair"), "split": ("backbone", "sidechain")}
    result = {name: hstack([matrices[key] for key in keys], format="csr") / np.sqrt(len(keys)) for name, keys in groups.items()}
    result["shared"] = hstack((result["chemical"], result["split"], matrices["long"]), format="csr") / np.sqrt(3.)
    return result


def kernel_matrix(matrices, weights, left, right, form, power):
    kernel = np.zeros((len(left), len(right)), dtype=float)
    for matrix, weight in zip(matrices, weights):
        a, b = matrix[left], matrix[right]
        if form != "dot":
            a_norm = np.asarray(a.multiply(a).sum(axis=1))
            b_norm = np.asarray(b.multiply(b).sum(axis=1)).T
        for start in range(0, len(left), 1024):
            stop = min(start + 1024, len(left))
            dot = (a[start:stop] @ b.T).toarray()
            if form == "dot":
                kernel[start:stop] += weight * dot
                continue
            norm = a_norm[start:stop]
            denominator = norm + b_norm - dot if form == "tanimoto" else np.sqrt(norm * b_norm)
            similarity = np.divide(dot, denominator, out=np.zeros_like(dot), where=denominator > 0)
            kernel[start:stop] += weight * (similarity / (2 - similarity) if form == "normalized" else similarity)
    if power != 1:
        kernel **= power
    return kernel


def physical_kernel(blocks, raw, embeddings, left, right, target, mixed=True):
    indices, form, _, _, power, _ = KERNEL_PLAN[target]
    matrices = [blocks[i] for i in indices]
    if form == "hybrid":
        kernel_weights = [.5 / len(matrices)] * len(matrices) + [.5 / len(raw)] * len(raw)
        matrices.extend(raw)
        form = "tanimoto"
    else:
        kernel_weights = [1. / len(matrices)] * len(matrices)
    kernel = kernel_matrix(matrices, kernel_weights, left, right, form, power)
    if mixed and target in MIXED_KERNELS:
        embedding = embeddings[MIXED_KERNELS[target]]
        if target == "FFV":
            embedding = embedding.astype(np.float32)
        kernel *= .5
        kernel += kernel_matrix([embedding], [.5], left, right, "dot", 1)
    return kernel


def predict_kernel(blocks, raw, embeddings, rows, test, y, weights, target):
    _, _, alpha, transform, _, _ = KERNEL_PLAN[target]
    values = transform_labels(y, transform)
    mean, scale = values.mean(), max(values.std(), 1e-12)
    regressor = KernelRidge(alpha=alpha, kernel="precomputed")
    regressor.fit(physical_kernel(blocks, raw, embeddings, rows, rows, target), (values - mean) / scale, sample_weight=weights)
    prediction = mean + scale * regressor.predict(physical_kernel(blocks, raw, embeddings, test, rows, target))
    return restore_labels(prediction, transform)


# 七、Tc 联合使用三个物性的真实训练标签，共享核利用同一结构的物性关联。
def task_correlation(values, rows):
    correlation = np.eye(len(rows))
    for i in range(len(rows)):
        for j in range(i):
            common = np.intersect1d(rows[i], rows[j])
            if len(common) >= 8:
                r = np.corrcoef(values[common, i], values[common, j])[0, 1]
                correlation[i, j] = correlation[j, i] = np.nan_to_num(r) * len(common) / (len(common) + 30)
    eigenvalues, eigenvectors = np.linalg.eigh(correlation)
    correlation = (eigenvectors * np.maximum(eigenvalues, .05)) @ eigenvectors.T
    norm = np.sqrt(np.diag(correlation))
    return correlation / norm[:, None] / norm[None, :]


def predict_joint_tc(blocks, raw, embeddings, training, valid, supplement, test):
    labels = training[list(JOINT_TASKS)].to_numpy(float)
    transformed = np.full_like(labels, np.nan)
    rows, weights, means, scales, values, penalties = [], [], [], [], [], []
    for j, target in enumerate(JOINT_TASKS):
        selected, w = training_rows(labels[:, j], valid, supplement, target)
        y = transform_labels(labels[selected, j], KERNEL_PLAN[target][3])
        mean, scale = y.mean(), max(y.std(), 1e-12)
        transformed[selected, j] = y
        rows.append(selected)
        weights.append(w)
        means.append(mean)
        scales.append(scale)
        values.append((y - mean) / scale)
        penalties.append(np.full(len(selected), 3 * KERNEL_PLAN[target][2]))
    correlation = task_correlation(transformed, rows)
    molecules = np.concatenate(rows)
    tasks = np.repeat(np.arange(len(rows)), [len(r) for r in rows])
    positions = [np.flatnonzero(tasks == j) for j in range(len(rows))]
    shared = embeddings["shared"]
    train = kernel_matrix([shared], [.85], molecules, molecules, "dot", 1) * correlation[np.ix_(tasks, tasks)]
    for j, target in enumerate(JOINT_TASKS):
        train[np.ix_(positions[j], positions[j])] += .15 * physical_kernel(blocks, raw, embeddings, rows[j], rows[j], target, mixed=False)
    w = np.sqrt(np.concatenate(weights))
    train *= w[:, None] * w[None, :]
    train.flat[::len(train) + 1] += np.concatenate(penalties)
    dual = w * solve(train, w * np.concatenate(values), assume_a="pos", check_finite=False, overwrite_a=True)
    cross = kernel_matrix([shared], [.85], test, molecules, "dot", 1) * correlation[0, tasks][None, :]
    cross[:, positions[0]] += .15 * physical_kernel(blocks, raw, embeddings, test, rows[0], "Tc", mixed=False)
    return np.exp(means[0] + scales[0] * (cross @ dual))


# 八、LightGBM 仅从当前训练样本筛选相关、非低频指纹位。
def select_columns(matrix, y, limit):
    support = np.asarray((matrix != 0).sum(axis=0)).ravel()
    mean = np.asarray(matrix.mean(axis=0)).ravel()
    variance = np.asarray(matrix.multiply(matrix).mean(axis=0)).ravel() - mean ** 2
    columns = np.flatnonzero((support >= 3) & (variance > 1e-10))
    if not len(columns):
        columns = np.arange(matrix.shape[1])
    if len(columns) > limit:
        covariance = np.asarray(matrix[:, columns].T @ (y - y.mean())).ravel()
        score = np.abs(covariance) / np.sqrt(np.maximum(variance[columns], 1e-10))
        columns = np.sort(columns[np.argsort(score, kind="stable")[-limit:]])
    return columns


def predict_boost(matrix, rows, test, y, weights, target, jobs):
    limit, leaves, minimum, iterations, transform = BOOST_PLAN[target]
    values = transform_labels(y, transform)
    train = matrix[rows]
    columns = select_columns(train, values, limit)
    regressor = LGBMRegressor(objective="regression", n_estimators=iterations, learning_rate=.045, num_leaves=leaves,
                             min_child_samples=minimum, subsample=.85, subsample_freq=1, colsample_bytree=.75,
                             reg_lambda=2., max_bin=63, verbosity=-1, force_col_wise=True, n_jobs=jobs, random_state=42)
    regressor.fit(train[:, columns].tocsr(), values, sample_weight=weights)
    return restore_labels(regressor.booster_.predict(matrix[test][:, columns].tocsr()), transform)


# 九、读取 Kaggle 数据，逐项训练并生成提交文件。
def run_submission(data_dir, output_file="/kaggle/working/submission.csv", jobs=4):
    training = prepare_training(Path(data_dir))
    test = pd.read_csv(Path(data_dir) / "test.csv", dtype="string", keep_default_na=False)
    if test.id.eq("").any() or test.id.duplicated().any():
        raise ValueError("Missing or duplicate test IDs")
    smiles = training.canonical.tolist() + [canonical_structure(text)[0] for text in test.SMILES]
    print("Generating fingerprints...", flush=True)
    structural = np.r_[training[list(JOINT_TASKS)].notna().any(axis=1), np.ones(len(test), dtype=bool)]
    features, valid, raw, families = fingerprints(smiles, structural)
    blocks = [csr_matrix(features[:, a:b], dtype=float) for a, b in zip(BOUNDS[:-1], BOUNDS[1:])]
    boost = hstack((csr_matrix(features[:, BOUNDS[4]:BOUNDS[9]], dtype=np.float32), *raw), format="csr", dtype=np.float32)
    segments = hstack((blocks[7], *(families[name] for name in ("ordinary", "long", "backbone", "sidechain", "functional"))), format="csr", dtype=np.float32)
    embeddings = hellinger_embeddings(families)
    n = len(training)
    test_rows = n + np.flatnonzero(valid[n:])
    supplement = training.supplement.to_numpy(bool)
    submission = test[["id"]].copy()
    for target in TARGETS:
        print(f"Training {target}...", flush=True)
        labels = training[target].to_numpy(float)
        rows, weights = training_rows(labels, valid[:n], supplement, target)
        y = labels[rows]
        prediction = np.full(len(test), np.median(y))
        weight = KERNEL_PLAN[target][-1]
        if len(test_rows):
            if target == "Tc":
                kernel_prediction = predict_joint_tc(blocks, raw, embeddings, training, valid[:n], supplement, test_rows)
            else:
                kernel_prediction = predict_kernel(blocks, raw, embeddings, rows, test_rows, y, weights, target)
            result = weight * kernel_prediction
            if weight < 1:
                if target == "Tg":
                    tree = ExtraTreesRegressor(n_estimators=256, max_features=.035, min_samples_leaf=5, random_state=42, n_jobs=jobs)
                    tree.fit(features[rows], y, sample_weight=weights)
                    tree_prediction = tree.predict(features[test_rows])
                else:
                    tree_prediction = predict_boost(segments if target == "Density" else boost, rows, test_rows, y, weights, target, jobs)
                result += (1 - weight) * tree_prediction
            prediction[valid[n:]] = result
        if target == "Tg":
            prediction = 1.0975 * prediction - .5245597837709521
        submission[target] = prediction
    if not np.isfinite(submission[list(TARGETS)].to_numpy()).all():
        raise ValueError("Invalid test predictions")
    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(output_file, index=False, lineterminator="\n")
    print(f"Saved {len(submission)} predictions to {output_file}", flush=True)
    return submission


if __name__ == "__main__":
    run_submission(next(Path("/kaggle/input").rglob("train.csv")).parent)
