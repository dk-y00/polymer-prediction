"""封端分子二维特征。用项目锁定的 RDKit 清单，排除药物评分和指纹密度。"""
from math import isfinite
import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors, rdPartialCharges

FUNCTIONS = {n: f for n, f in Descriptors.descList
             if n != "qed" and not n.startswith("FpDensityMorgan")}
NAMES = [*FUNCTIONS, "GraphDiameter", "WienerIndex"]
DESCRIPTIONS = {
    "SPS": "归一化空间复杂度指数", "MolWt": "平均相对分子质量",
    "HeavyAtomMolWt": "重原子的平均相对原子质量之和", "ExactMolWt": "精确质量",
    "NumValenceElectrons": "价电子数", "NumRadicalElectrons": "自由基电子数",
    "AvgIpc": "平均信息含量指数", "Ipc": "信息含量指数", "BalabanJ": "Balaban 拓扑指数",
    "BertzCT": "Bertz 结构复杂度", "HallKierAlpha": "Hall–Kier 形状修正参数",
    "LabuteASA": "Labute 近似可及表面积", "TPSA": "拓扑极性表面积",
    "FractionCSP3": "碳原子中 sp³ 碳的比例", "HeavyAtomCount": "重原子数",
    "NHOHCount": "NH 和 OH 的氢计数", "NOCount": "氮氧原子总数",
    "NumAmideBonds": "酰胺键数", "NumAtomStereoCenters": "原子立体中心数",
    "NumBridgeheadAtoms": "桥头原子数", "NumHAcceptors": "氢键受体数",
    "NumHDonors": "氢键供体数", "NumHeteroatoms": "杂原子数", "NumHeterocycles": "杂环数",
    "NumRotatableBonds": "可旋转键数", "NumSpiroAtoms": "螺原子数",
    "NumUnspecifiedAtomStereoCenters": "未指定构型的原子立体中心数",
    "Phi": "Kier 柔性指数", "RingCount": "总环数", "MolLogP": "Crippen 脂水分配系数估计值的对数",
    "MolMR": "Crippen 摩尔折射率", "GraphDiameter": "最大原子对拓扑距离（键数）",
    "WienerIndex": "不重复原子对的最短路径长度之和",
}
for prefix, label in [("Max", "最大"), ("Min", "最小"), ("MaxAbs", "最大绝对"), ("MinAbs", "最小绝对")]:
    DESCRIPTIONS[prefix + "EStateIndex"] = label + "电拓扑状态指数"
    DESCRIPTIONS[prefix + "PartialCharge"] = label + "部分电荷"
for kind, label in [("Aliphatic", "非芳香"), ("Aromatic", "芳香"), ("Saturated", "饱和")]:
    for end, ring in [("Rings", "环"), ("Carbocycles", "碳环"), ("Heterocycles", "杂环")]:
        DESCRIPTIONS["Num" + kind + end] = label + ring + "数"


def describe(name):
    if name in DESCRIPTIONS:
        return DESCRIPTIONS[name]
    if name.startswith("fr_"):
        return "片段计数 · " + (FUNCTIONS[name].__doc__ or name).strip()
    for prefix, label in {
        "PEOE_VSA": "按部分电荷分箱的表面积", "SMR_VSA": "按摩尔折射率贡献分箱的表面积",
        "SlogP_VSA": "按 LogP 贡献分箱的表面积", "EState_VSA": "按电拓扑状态分箱的表面积",
        "VSA_EState": "按表面积分箱的电拓扑状态和", "Chi": "连接性指数",
        "Kappa": "Kier 形状指数", "BCUT2D_": "按质量、电荷、LogP 或折射率加权的矩阵特征值",
    }.items():
        if name.startswith(prefix):
            return label + " · " + name[len(prefix):]
    raise KeyError(name)


def capped_features(mol):
    out, errors = {}, []
    # 部分原子电荷为 NaN 时，极值和 VSA 分箱仍可能返回貌似正常的有限数。
    try:
        rdPartialCharges.ComputeGasteigerCharges(mol)
        valid_charges = all(isfinite(a.GetDoubleProp(k)) for a in mol.GetAtoms()
                            for k in ("_GasteigerCharge", "_GasteigerHCharge"))
    except (ValueError, RuntimeError, KeyError):
        valid_charges = False
    with np.errstate(all="ignore"):
        for name, fn in FUNCTIONS.items():
            try:
                if not valid_charges and (name.endswith("PartialCharge") or name.startswith("PEOE_VSA")):
                    raise ValueError("invalid atomic Gasteiger charges")
                x = float(fn(mol))
                if not isfinite(x):
                    raise ValueError("non-finite value")
                out[name] = x
            except Exception as exc:
                out[name] = None
                errors.append((name, str(exc)))
    dist = Chem.GetDistanceMatrix(mol)
    out["GraphDiameter"] = float(dist.max())
    out["WienerIndex"] = float(dist.sum() / 2)
    return out, errors
