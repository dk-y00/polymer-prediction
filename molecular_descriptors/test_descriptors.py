import unittest
from math import isfinite

from .extract_descriptors import extract, NAMES, feature_info
from .polymer_features import PATH


class TestFeatures(unittest.TestCase):
    def test_ethane(self):
        f, errors, notes, capped = extract("*CC*")
        self.assertEqual((errors, notes, capped), ([], [], "CC"))
        self.assertEqual(f["H_count"], 4)
        self.assertAlmostEqual(f["RepeatUnitMolWt"], 28.054, places=3)
        self.assertAlmostEqual(f["MolWt"], 30.070, places=3)
        self.assertEqual(f["backbone_length"], 2)
        self.assertEqual(f["WienerIndex"], 1)
        self.assertEqual(f["GraphDiameter"], 1)
        self.assertEqual(set(f), set(NAMES))
        self.assertEqual([row[0] for row in feature_info()], NAMES)
        self.assertTrue(all(isfinite(x) for x in f.values()))

    def test_connectivity_survives_capping(self):
        a, _, _, cap_a = extract("*C(*)O")
        b, _, _, cap_b = extract("*CO*")
        self.assertEqual(cap_a, cap_b)
        self.assertEqual((a["backbone_length"], b["backbone_length"]), (1, 2))
        self.assertEqual((a["backbone_hetero_ratio"], b["backbone_hetero_ratio"]), (0, 0.5))
        self.assertEqual((a["max_branch_depth"], b["max_branch_depth"]), (1, 0))

    def test_special_attachments(self):
        f, _, notes, cap = extract("*=CC=*")
        self.assertIn("double_cap_CH2", notes)
        self.assertEqual(cap, "C=CC=C")
        self.assertEqual(f["C_count"], 2)
        self.assertEqual(f["attachment_double_bond_count"], 2)
        f, _, notes, cap = extract("*O*CC*")
        self.assertIn("contract_bridge", notes)
        self.assertEqual(cap, "CCO")
        self.assertTrue(all(f[k] is None for k in PATH))
        for s in ["*CC", "*CC(*)C*", "*CC(*)C(*)C*"]:
            f, _, notes, _ = extract(s)
            self.assertIn("no_two_terminal_path", notes)
            self.assertTrue(all(f[k] is None for k in PATH))
            self.assertIsNotNone(f["MolWt"])

    def test_zero_bonds(self):
        f, _, _, _ = extract("*C*")
        self.assertEqual(f["backbone_length"], 1)
        self.assertEqual(f["rotatable_ratio"], 0)
        self.assertEqual(f["double_bond_ratio"], 0)

    def test_invalid(self):
        for s in ["", "*", "C.C"]:
            f, errors, _, _ = extract(s)
            self.assertFalse(f)
            self.assertEqual(errors[0][0], "parse")

    def test_invalid_atomic_charges(self):
        f, errors, _, _ = extract("*[Se]c1c(Cl)c(Cl)c(*)c(Cl)c1Cl")
        self.assertTrue(errors)
        self.assertTrue(all(f[k] is None for k in NAMES
                            if k.endswith("PartialCharge") or k.startswith("PEOE_VSA")))
        self.assertGreater(f["MolWt"], 0)


if __name__ == "__main__":
    unittest.main()
