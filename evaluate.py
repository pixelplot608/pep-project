"""
Evaluate a trained model: metrics and confusion matrix.
"""

from __future__ import annotations

import argparse
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

from data_loader import get_data_generators


def evaluate_model(model_path: str, test_gen: Any) -> None:
    """
    Load a saved ``.h5`` model, run test evaluation and predictions, print metrics,
    and save ``confusion_matrix.png`` in the current working directory.
    """
    class_names = [
        "MildDemented",
        "ModerateDemented",
        "NonDemented",
        "VeryMildDemented",
    ]

    model = tf.keras.models.load_model(model_path)
    results = model.evaluate(test_gen, verbose=1)
    test_loss = float(results[0])
    test_accuracy = float(results[1])
    print(f"Test loss: {test_loss:.6f}")
    print(f"Test accuracy: {test_accuracy:.6f}")

    test_gen.reset()
    y_pred_proba = model.predict(test_gen, verbose=1)
    y_pred = np.argmax(y_pred_proba, axis=1)
    y_true = np.asarray(test_gen.classes)

    print(classification_report(y_true, y_pred, target_names=class_names, digits=4))

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
    )
    plt.ylabel("True")
    plt.xlabel("Predicted")
    plt.title("Confusion matrix")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=150)
    plt.close()
    print("Saved confusion matrix to confusion_matrix.png")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate Alzheimer's MRI model on test split")
    p.add_argument(
        "--model_path",
        type=str,
        default="best_model.h5",
        help="Path to saved model (.h5), e.g. best_model.h5",
    )
    p.add_argument(
        "--data_dir",
        type=str,
        required=True,
        help="Path to dataset_split folder (contains train/, val/, test/)",
    )
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--img_size", type=int, default=224)
    return p.parse_args()


def run(args: argparse.Namespace) -> None:
    img_size = (args.img_size, args.img_size)
    _, _, test_gen = get_data_generators(
        args.data_dir,
        target_size=img_size,
        batch_size=args.batch_size,
    )
    evaluate_model(args.model_path, test_gen)


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
