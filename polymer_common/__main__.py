import argparse
import csv
from pathlib import Path

from . import TARGETS
from .contracts import ensure_distinct_output, make_submission, write_json
from .metric import score_oof


PACKAGE_DIR = Path(__file__).resolve().parent
DATA_DIR = PACKAGE_DIR.parent / "neurips-open-polymer-prediction-2025"
PREPARED_DIR = PACKAGE_DIR / "prepared"


def main(argv=None):
    parser = argparse.ArgumentParser(description="Shared Open Polymer Prediction data and evaluation tools")
    commands = parser.add_subparsers(dest="command", required=True)

    prepare = commands.add_parser("prepare", help="Clean official training data and freeze grouped folds")
    prepare.add_argument("--train", type=Path, default=DATA_DIR / "train.csv",
                         help="defaults to train.csv in the sibling competition data folder")
    prepare.add_argument("--out-dir", type=Path, default=PREPARED_DIR,
                         help="defaults to polymer_common/prepared")
    prepare.add_argument("--folds", type=int, default=5)
    prepare.add_argument("--seed", type=int, default=42)

    test = commands.add_parser("prepare-test", help="Canonicalize test SMILES and preserve all IDs")
    test.add_argument("--test", type=Path, default=DATA_DIR / "test.csv",
                      help="defaults to test.csv in the sibling competition data folder")
    test.add_argument("--output", type=Path, default=PREPARED_DIR / "test_clean.csv",
                      help="defaults to polymer_common/prepared/test_clean.csv")

    score = commands.add_parser("score", help="Validate and score complete out-of-fold predictions")
    score.add_argument("--prepared-dir", type=Path, default=PREPARED_DIR,
                       help="defaults to polymer_common/prepared")
    score.add_argument("--predictions", type=Path, required=True)
    score.add_argument("--output", type=Path, required=True)

    submit = commands.add_parser("submission", help="Validate and reorder inference predictions for Kaggle")
    submit.add_argument("--test", type=Path, default=DATA_DIR / "test.csv",
                        help="defaults to the local sample test.csv; set this explicitly for Kaggle evaluation")
    submit.add_argument("--predictions", type=Path, required=True)
    submit.add_argument("--output", type=Path, required=True)

    args = parser.parse_args(argv)
    try:
        if args.command == "prepare":
            from .prepare import prepare_training

            result = prepare_training(args.train, args.out_dir, n_splits=args.folds, seed=args.seed)
            print(f"Prepared {result['kept_rows']} rows in {result['n_splits']} folds; "
                  f"{result['rejected_rows']} rejected.")
        elif args.command == "prepare-test":
            from .prepare import prepare_test

            count, failed = prepare_test(args.test, args.output)
            print(f"Prepared {count} test rows; {failed} require fallback predictions.")
        elif args.command == "score":
            ensure_distinct_output(
                args.output, args.predictions,
                *(args.prepared_dir / filename for filename in (
                    "train_clean.csv", "folds.csv", "manifest.json", "train_rejected.csv", "oof_template.csv"
                )),
            )
            result = score_oof(args.prepared_dir, args.predictions)
            write_json(result, args.output)
            print(f"Pooled OOF wMAE: {result['pooled']['wmae']:.8f}")
            for target in TARGETS:
                row = result["pooled"]["targets"][target]
                print(f"  {target:7s} MAE={row['mae']:.8g} (n={row['n']})")
        elif args.command == "submission":
            count = make_submission(args.test, args.predictions, args.output)
            print(f"Wrote {count} validated submission rows to {args.output}")
    except (ValueError, OSError, ImportError, KeyError, csv.Error) as exc:
        parser.exit(2, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
