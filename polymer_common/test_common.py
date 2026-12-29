from pathlib import Path
from tempfile import TemporaryDirectory
from contextlib import redirect_stdout
from io import StringIO
import json
import unittest

import numpy as np
import pandas as pd

from . import OOF_COLUMNS, SUBMISSION_COLUMNS, TARGETS
from .__main__ import main
from .contracts import make_submission, read_csv, write_csv
from .metric import score_arrays, score_oof
from .prepare import annotate_structures, prepare_test, prepare_training


class MetricTests(unittest.TestCase):
    def test_paper_formula_with_missing_labels(self):
        truth = np.array([
            [0, 0, np.nan, 0, 0],
            [2, np.nan, 0, 0, 0],
        ])
        prediction = np.array([[2, 4, 99, 0, 0], [4, 99, 8, 0, 0]])
        ranges = dict(zip(TARGETS, (2, 4, 8, 1, 1)))
        denominator = 2 + 3 / np.sqrt(2)
        expected = 5 * (2 / np.sqrt(2) + 2) / denominator / 2
        result = score_arrays(truth, prediction, ranges)
        self.assertAlmostEqual(result["wmae"], expected)
        self.assertAlmostEqual(sum(x["wmae_contribution"] for x in result["targets"].values()), expected)
        self.assertEqual(result["targets"]["FFV"]["n"], 1)
        self.assertEqual(result["targets"]["Tg"]["mae"], 2)

    def test_absent_target_and_invalid_predictions(self):
        truth = [[1, np.nan, 3, 4, 5]]
        ranges = dict.fromkeys(TARGETS, 1)
        result = score_arrays(truth, [[1, 123, 3, 4, 5]], ranges)
        self.assertEqual(result["wmae"], 0)
        self.assertIsNone(result["targets"]["FFV"]["mae"])
        with self.assertRaisesRegex(ValueError, "finite"):
            score_arrays(truth, [[1, np.nan, 3, 4, 5]], ranges)


class DataContractTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_structure_group_ignores_map_and_stereo_but_model_input_retains_stereo(self):
        frame = pd.DataFrame({"SMILES": ["[*:1]CC[*:2]", "*CC*", "F[C@H](Cl)Br", "F[C@@H](Cl)Br"]})
        parsed = annotate_structures(frame)
        self.assertEqual(parsed.loc[0, "canonical_smiles"], parsed.loc[1, "canonical_smiles"])
        self.assertEqual(parsed.loc[0, "attachment_count"], 2)
        self.assertNotEqual(parsed.loc[2, "canonical_smiles"], parsed.loc[3, "canonical_smiles"])
        self.assertEqual(parsed.loc[2, "group_id"], parsed.loc[3, "group_id"])

    def test_training_outputs_and_shuffled_oof(self):
        rows = [[f"{i:03d}", "*" + "C" * (i + 1) + "*", *[i + j for j in range(5)]] for i in range(30)]
        rows.extend([["dup", "[*:1]CC[*:2]", 12, 2, 3, 4, 5],
                     ["bad", "this is not smiles", *([60] * 5)],
                     ["unlabeled", "CC(=O)O", *([""] * 5)]])
        raw = self.root / "train.csv"
        prepared = self.root / "prepared"
        write_csv(pd.DataFrame(rows, columns=("id", "SMILES", *TARGETS)), raw)
        manifest = prepare_training(raw, prepared)
        self.assertEqual(manifest["rejection_counts"], {"invalid_smiles": 1, "no_labels": 1})
        self.assertEqual(manifest["metric_reference_ranges"]["Tg"], 60)
        self.assertEqual(manifest["conflicting_canonical_groups_by_target"]["Tg"], 1)
        clean = read_csv(prepared / "train_clean.csv", ("id", "fold", "group_id", *TARGETS))
        self.assertEqual(clean["id"].iloc[0], "000")
        self.assertEqual(clean.groupby("group_id")["fold"].nunique().max(), 1)
        self.assertEqual(set(clean["fold"]), set("01234"))
        second = prepare_training(raw, self.root / "repeat")
        self.assertEqual(second["artifact_sha256"], manifest["artifact_sha256"])
        template = read_csv(prepared / "oof_template.csv", OOF_COLUMNS, exact=True)
        self.assertTrue(template[list(TARGETS)].eq("").all().all())

        path = self.root / "oof.csv"
        oof = clean.loc[:, list(OOF_COLUMNS)].iloc[::-1].copy()
        write_csv(oof, path)
        self.assertEqual(score_oof(prepared, path)["pooled"]["wmae"], 0)
        write_csv(oof.iloc[:-1], path)
        with self.assertRaisesRegex(ValueError, "IDs mismatch"):
            score_oof(prepared, path)
        oof.iloc[0, 1] = str((int(oof.iloc[0, 1]) + 1) % 5)
        write_csv(oof, path)
        with self.assertRaisesRegex(ValueError, "OOF fold mismatch"):
            score_oof(prepared, path)

        clean.loc[0, "Tg"] = "999"
        write_csv(clean, prepared / "train_clean.csv")
        with self.assertRaisesRegex(ValueError, "version recorded"):
            score_oof(prepared, path)

    def test_test_cleaning_keeps_invalid_ids_and_submission_orders_rows(self):
        raw = self.root / "test.csv"
        clean = self.root / "test_clean.csv"
        write_csv(pd.DataFrame({"id": ["02", "01"], "SMILES": ["broken", "*CO*"]}), raw)
        self.assertEqual(prepare_test(raw, clean), (2, 1))
        cleaned = read_csv(clean, ("id", "parse_status"))
        self.assertEqual(cleaned["parse_status"].tolist(), ["invalid_smiles", "ok"])
        predictions = self.root / "predictions.csv"
        submission = self.root / "submission.csv"
        frame = pd.DataFrame([["01", 1, 2, 3, 4, 5], ["02", 6, 7, 8, 9, 10]], columns=SUBMISSION_COLUMNS)
        write_csv(frame, predictions)
        self.assertEqual(make_submission(raw, predictions, submission), 2)
        output = read_csv(submission, SUBMISSION_COLUMNS, exact=True)
        self.assertEqual(output["id"].tolist(), ["02", "01"])
        self.assertEqual(tuple(output.columns), SUBMISSION_COLUMNS)
        frame["Tc"] = frame["Tc"].astype(float)
        frame.loc[0, "Tc"] = np.inf
        write_csv(frame, predictions)
        with self.assertRaisesRegex(ValueError, "non-finite Tc"):
            make_submission(raw, predictions, submission)

    def test_cli_runs_prepare_score_and_submission(self):
        raw = self.root / "train.csv"
        test = self.root / "test.csv"
        prepared = self.root / "prepared"
        oof = self.root / "oof.csv"
        metrics = self.root / "metrics.json"
        test_clean = self.root / "test_clean.csv"
        predictions = self.root / "predictions.csv"
        submission = self.root / "submission.csv"
        train_rows = []
        for i in range(20):
            labels = [i + offset if i % (2 + offset) != 0 else "" for offset in range(5)]
            train_rows.append([str(i), "*" + "C" * (i + 1) + "O*", *labels])
        write_csv(pd.DataFrame(train_rows, columns=("id", "SMILES", *TARGETS)), raw)
        write_csv(pd.DataFrame([["09", "*CO*"], ["08", "*CCO*"]], columns=("id", "SMILES")), test)
        write_csv(pd.DataFrame([["08", 1, 1, 1, 1, 1], ["09", 2, 2, 2, 2, 2]], columns=SUBMISSION_COLUMNS), predictions)
        with redirect_stdout(StringIO()):
            main(["prepare", "--train", str(raw), "--out-dir", str(prepared), "--folds", "2"])
            clean = read_csv(prepared / "train_clean.csv", OOF_COLUMNS)
            write_csv(clean[list(OOF_COLUMNS)].replace("", "0"), oof)
            main(["score", "--prepared-dir", str(prepared), "--predictions", str(oof), "--output", str(metrics)])
            main(["prepare-test", "--test", str(test), "--output", str(test_clean)])
            main(["submission", "--test", str(test), "--predictions", str(predictions), "--output", str(submission)])
        self.assertEqual(json.loads(metrics.read_text(encoding="utf-8"))["pooled"]["wmae"], 0)
        self.assertEqual(read_csv(test_clean, ("id", "SMILES"))["id"].tolist(), ["09", "08"])
        self.assertEqual(read_csv(submission, SUBMISSION_COLUMNS)["id"].tolist(), ["09", "08"])


if __name__ == "__main__":
    unittest.main()
