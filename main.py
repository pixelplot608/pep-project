"""
Entry point for Alzheimer's MRI classification workflows.
Delegates to train, evaluate, predict, or the full pipeline.
"""

from __future__ import annotations

import argparse
import os

# -----------------------------------------------------------------------------
# Paths — edit these to match your data layout (paths are absolute via __file__)
# -----------------------------------------------------------------------------
_BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Root folder that contains class subfolders (MildDemented, …) — typically
# ``.../AugmentedAlzheimerDataset`` or a parent that contains it (see data_loader).
AUGMENTED_ALZHEIMER_DATASET = os.path.join(_BASE_DIR, "AugmentedAlzheimerDataset")

# Parent directory where ``split_data()`` will create ``dataset_split/``
SPLIT_OUTPUT_DIRECTORY = _BASE_DIR

# Result of ``split_data()`` — train / val / test with class subfolders
DATASET_SPLIT = os.path.join(SPLIT_OUTPUT_DIRECTORY, "dataset_split")

# Checkpoint from ``train_model()`` (ModelCheckpoint); used by ``evaluate_model()``
BEST_MODEL_H5 = os.path.join(_BASE_DIR, "best_model.h5")

# Output of ``clean_dataset()``
DATA_ISSUES_LOG = os.path.join(_BASE_DIR, "data_issues.log")


def run_pipeline() -> None:
    """Explore → clean → split → train → evaluate using the constants above."""
    os.chdir(_BASE_DIR)

    from data_loader import clean_dataset, explore_dataset, get_data_generators, split_data
    from evaluate import evaluate_model
    from model import build_model
    from train import train_model

    explore_dataset(AUGMENTED_ALZHEIMER_DATASET)
    clean_dataset(AUGMENTED_ALZHEIMER_DATASET, log_filename=DATA_ISSUES_LOG)
    split_data(AUGMENTED_ALZHEIMER_DATASET, SPLIT_OUTPUT_DIRECTORY)

    train_gen, val_gen, test_gen = get_data_generators(DATASET_SPLIT)
    model = build_model()
    train_model(model, train_gen, val_gen)
    evaluate_model(BEST_MODEL_H5, test_gen)

    print("Training complete. Model saved as best_model.h5")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Alzheimer's MRI classification (MildDemented, ModerateDemented, NonDemented, VeryMildDemented)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser(
        "pipeline",
        help="Full run: explore, clean, split, train, evaluate (uses paths at top of main.py)",
    )

    p_train = sub.add_parser("train", help="Train the model only")
    p_train.add_argument("--data_dir", type=str, required=True)
    p_train.add_argument("--batch_size", type=int, default=32)
    p_train.add_argument("--img_size", type=int, default=224)
    p_train.add_argument("--output_dir", type=str, default="artifacts")
    p_train.add_argument("--model_name", type=str, default="alzheimer_mri_model.keras")

    p_eval = sub.add_parser("evaluate", help="Evaluate on test split only")
    p_eval.add_argument("--model_path", type=str, default="best_model.h5")
    p_eval.add_argument("--data_dir", type=str, required=True)
    p_eval.add_argument("--batch_size", type=int, default=32)
    p_eval.add_argument("--img_size", type=int, default=224)

    p_pred = sub.add_parser("predict", help="Predict on image file(s)")
    p_pred.add_argument("--model_path", type=str, default="best_model.h5")
    p_pred.add_argument("--image", type=str, action="append", dest="images", required=True)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "pipeline":
        run_pipeline()
    elif args.command == "train":
        from train import run as train_run

        train_run(args)
    elif args.command == "evaluate":
        from evaluate import run as evaluate_run

        evaluate_run(args)
    elif args.command == "predict":
        from predict import run as predict_run

        predict_run(args)
    else:
        parser.print_help()
        raise SystemExit(1)


if __name__ == "__main__":
    main()
