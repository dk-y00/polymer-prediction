"""每个比率的分子和分母均来自同一种分子表示。"""
RATIOS = {
    "aromatic_ratio": ("unit_aromatic_atoms", "unit_heavy_atoms"),
    "heteroatom_ratio": ("unit_hetero_atoms", "unit_heavy_atoms"),
    "oxygen_ratio": ("O_count", "unit_heavy_atoms"),
    "nitrogen_ratio": ("N_count", "unit_heavy_atoms"),
    "fluorine_ratio": ("F_count", "unit_heavy_atoms"),
    "carbon_ratio": ("C_count", "unit_heavy_atoms"),
    "silicon_ratio": ("Si_count", "unit_heavy_atoms"),
    "ring_density": ("RingCount", "HeavyAtomCount"),
    "rotatable_ratio": ("NumRotatableBonds", "capped_bonds"),
    "double_bond_ratio": ("DoubleBondCount", "unit_bonds"),
    "conjugated_ratio": ("ConjugatedBondCount", "unit_bonds"),
    "hbond_density": ("hbond_sum", "HeavyAtomCount"),
    "TPSA_per_atom": ("TPSA", "HeavyAtomCount"),
    "MolMR_per_atom": ("MolMR", "HeavyAtomCount"),
    "mass_per_atom": ("RepeatUnitMolWt", "unit_heavy_atoms"),
    "TPSA_per_mass": ("TPSA", "MolWt"),
}


def ratio_features(values, capped):
    data = dict(values)
    data["unit_hetero_atoms"] = data["unit_heavy_atoms"] - data["C_count"]
    data["capped_bonds"] = capped.GetNumBonds() if capped is not None else None
    hba, hbd = data.get("NumHAcceptors"), data.get("NumHDonors")
    data["hbond_sum"] = hba + hbd if None not in (hba, hbd) else None
    result = {}
    for name, (num, denom) in RATIOS.items():
        a, b = data.get(num), data.get(denom)
        result[name] = None if None in (a, b) else (a / b if b else 0.0)
    return result
