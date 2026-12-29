"""从未封端的重复单元提取连接点、路径和组成信息。"""
from collections import Counter, deque
from rdkit import Chem
from rdkit.Chem import Descriptors, Lipinski

ELEMENTS = ("C", "H", "O", "N", "S", "F", "Cl", "Br", "I", "Si", "P", "B")
COMPOSITION = {f"{e}_count": f"原重复单元中 {e} 原子数（含隐式氢）" for e in ELEMENTS}
COMPOSITION.update({
    "Halogen_count": "F、Cl、Br、I 原子总数",
    "RepeatUnitMolWt": "原重复单元平均相对分子质量，扣除虚拟原子，不含封端",
    "unit_heavy_atoms": "原重复单元重原子数，不含连接点",
    "unit_bonds": "两端均为真实重原子的键数",
    "unit_aromatic_atoms": "原重复单元芳香重原子数",
    "SingleBondCount": "真实重原子之间的单键数",
    "DoubleBondCount": "真实重原子之间的双键数",
    "TripleBondCount": "真实重原子之间的三键数",
    "AromaticBondCount": "真实重原子之间的芳香键数",
    "ConjugatedBondCount": "真实重原子之间的共轭键数",
})
STRUCTURE = {
    "attachment_count": "虚拟原子总数",
    "attachment_double_bond_count": "与虚拟原子相接的双键数",
    "attachment_bridge_count": "与两个原子相连的非末端虚拟原子数",
    "attachment_aromatic_count": "连接点与芳香原子的邻接次数",
    **{f"attachment_{e}_count": f"连接点与 {e} 的邻接次数" for e in ("C", "N", "O")},
    "branch_point_count": "邻居数至少为 3 的非环重原子数，邻居含连接点",
    "branch_density": "分支点数 / 重原子数",
    "terminal_atom_count": "只有一个邻居的重原子数，邻居含连接点",
    "has_backbone_path": "是否恰有两个末端连接点并能定义路径",
}
PATH = {
    "backbone_length": "两连接点最短路径上的重原子数，不含连接点",
    "backbone_bond_count": "路径内部键数",
    "backbone_atom_ratio": "路径重原子数 / 重原子数",
    "backbone_aromatic_ratio": "路径内芳香重原子比例",
    "backbone_hetero_ratio": "路径内杂原子比例",
    "backbone_ring_ratio": "路径内环原子比例",
    "backbone_double_bonds": "路径内部双键数",
    "backbone_rotatable_bonds": "路径内匹配 RDKit RotatableBondSmarts 的键数",
    "backbone_conjugated_ratio": "路径内共轭键比例，无内部键时记 0",
    "off_path_atom_count": "最短路径外重原子数，含环的其他部分",
    "off_path_atom_ratio": "路径外重原子占全部重原子的比例",
    "off_path_aromatic_ratio": "路径外重原子中芳香原子比例，无路径外原子时记 0",
    "max_branch_depth": "真实重原子到所选最短路径的最大图距离，含环的其他部分",
}


def attachment_sites(mol):
    return [a for a in mol.GetAtoms() if a.GetAtomicNum() == 0]


def cap_unit(mol):
    """单键端补 H，双键端用 =CH2 保留键级；桥接星号按邻接原子直连近似。"""
    rw = Chem.RWMol(mol)
    bridges = []
    for site in attachment_sites(rw):
        neighbors = site.GetNeighbors()
        if any(a.GetAtomicNum() == 0 for a in neighbors):
            raise ValueError("adjacent dummy atoms")
        orders = [b.GetBondTypeAsDouble() for b in site.GetBonds()]
        if orders in ([1.0], [2.0]):
            site.SetAtomicNum(1 if orders == [1.0] else 6)
            site.SetNoImplicit(False)
            site.SetIsotope(0)
        elif orders == [1.0, 1.0]:
            i, j = [a.GetIdx() for a in neighbors]
            if rw.GetBondBetweenAtoms(i, j) is not None:
                raise ValueError("bridge neighbors are already bonded")
            rw.AddBond(i, j, Chem.BondType.SINGLE)
            bridges.append(site.GetIdx())
        else:
            raise ValueError(f"unsupported attachment bonds: {orders}")
    for idx in sorted(bridges, reverse=True):
        rw.RemoveAtom(idx)
    capped = Chem.RemoveHs(rw.GetMol(), sanitize=True)
    if not capped.GetNumHeavyAtoms() or attachment_sites(capped):
        raise ValueError("invalid capped molecule")
    return capped


def path_features(mol, path, heavy):
    nodes = set(path)
    atoms = [mol.GetAtomWithIdx(i) for i in path]
    bonds = [mol.GetBondBetweenAtoms(i, j) for i, j in zip(path, path[1:])]
    outside = [a for a in heavy if a.GetIdx() not in nodes]
    rot = {frozenset(pair) for pair in mol.GetSubstructMatches(Lipinski.RotatableBondSmarts)}
    # 多源 BFS，避免对每个路径外原子反复求最短路。
    distance = dict.fromkeys(path, 0)
    queue = deque(path)
    while queue:
        i = queue.popleft()
        for a in mol.GetAtomWithIdx(i).GetNeighbors():
            j = a.GetIdx()
            if a.GetAtomicNum() > 1 and j not in distance:
                distance[j] = distance[i] + 1
                queue.append(j)
    return {
        "backbone_length": len(path),
        "backbone_bond_count": len(bonds),
        "backbone_atom_ratio": len(path) / len(heavy),
        "backbone_aromatic_ratio": sum(a.GetIsAromatic() for a in atoms) / len(path),
        "backbone_hetero_ratio": sum(a.GetAtomicNum() != 6 for a in atoms) / len(path),
        "backbone_ring_ratio": sum(a.IsInRing() for a in atoms) / len(path),
        "backbone_double_bonds": sum(b.GetBondTypeAsDouble() == 2 for b in bonds),
        "backbone_rotatable_bonds": sum(frozenset(pair) in rot for pair in zip(path, path[1:])),
        "backbone_conjugated_ratio": sum(b.GetIsConjugated() for b in bonds) / max(len(bonds), 1),
        "off_path_atom_count": len(outside),
        "off_path_atom_ratio": len(outside) / len(heavy),
        "off_path_aromatic_ratio": sum(a.GetIsAromatic() for a in outside) / max(len(outside), 1),
        "max_branch_depth": max(distance.values()),
    }


def unit_features(mol):
    sites = attachment_sites(mol)
    heavy = [a for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
    if not heavy:
        raise ValueError("no heavy atoms")
    counts = Counter(a.GetSymbol() for a in heavy)
    counts["H"] = sum(a.GetTotalNumHs(includeNeighbors=True) for a in heavy)
    bonds = [b for b in mol.GetBonds()
             if min(b.GetBeginAtom().GetAtomicNum(), b.GetEndAtom().GetAtomicNum()) > 1]
    orders = Counter(b.GetBondTypeAsDouble() for b in bonds)
    anchors = [a for site in sites for a in site.GetNeighbors()]
    branches = sum(a.GetDegree() >= 3 and not a.IsInRing() for a in heavy)
    features = {
        **{f"{e}_count": counts[e] for e in ELEMENTS},
        "Halogen_count": sum(counts[e] for e in ("F", "Cl", "Br", "I")),
        "RepeatUnitMolWt": Descriptors.MolWt(mol) - sum(a.GetMass() for a in sites),
        "unit_heavy_atoms": len(heavy),
        "unit_bonds": len(bonds),
        "unit_aromatic_atoms": sum(a.GetIsAromatic() for a in heavy),
        "SingleBondCount": orders[1], "DoubleBondCount": orders[2],
        "TripleBondCount": orders[3], "AromaticBondCount": orders[1.5],
        "ConjugatedBondCount": sum(b.GetIsConjugated() for b in bonds),
        "attachment_count": len(sites),
        "attachment_double_bond_count": sum(b.GetBondTypeAsDouble() == 2 for s in sites for b in s.GetBonds()),
        "attachment_bridge_count": sum(s.GetDegree() == 2 for s in sites),
        "attachment_aromatic_count": sum(a.GetIsAromatic() for a in anchors),
        **{f"attachment_{e}_count": sum(a.GetSymbol() == e for a in anchors) for e in ("C", "N", "O")},
        "branch_point_count": branches, "branch_density": branches / len(heavy),
        "terminal_atom_count": sum(a.GetDegree() == 1 for a in heavy),
    }
    path = ()
    if len(sites) == 2 and all(s.GetDegree() == 1 for s in sites):
        path = Chem.GetShortestPath(mol, sites[0].GetIdx(), sites[1].GetIdx())[1:-1]
    features["has_backbone_path"] = int(bool(path))
    features.update(path_features(mol, path, heavy) if path else dict.fromkeys(PATH, None))
    return features
