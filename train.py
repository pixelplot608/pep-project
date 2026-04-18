"""
Train the Alzheimer's MRI classifier.
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Any

import tensorflow as tf

from data_loader import CLASS_NAMES, get_data_generators
from model import build_model

try:
    import matplotlib.pyplot as plt
except ImportError:
    plt = None


def _to_json_safe(value: Any) -> Any:
    """Convert TensorFlow/NumPy values into plain Python JSON-serializable types."""
    if isinstance(value, tf.Tensor):
        return _to_json_safe(value.numpy())

    # Handle NumPy scalars/arrays without importing numpy directly.
    if hasattr(value, "item") and callable(value.item):
        try:
            return value.item()
        except (TypeError, ValueError):
            pass
    if hasattr(value, "tolist") and callable(value.tolist):
        try:
            return [_to_json_safe(v) for v in value.tolist()]
        except (TypeError, ValueError):
            pass

    if isinstance(value, dict):
        return {str(k): _to_json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_json_safe(v) for v in value]
    return value


def save_history_safely(history: tf.keras.callbacks.History, out_path: str) -> None:
    """
    Save Keras History to JSON without crashing on Tensor/NumPy objects.
    Falls back to plain string values if a field is still not serializable.
    """
    safe_history = _to_json_safe(history.history)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    try:
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(safe_history, f, indent=2)
    except TypeError:
        # Defensive fallback so training does not fail because of logging.
        fallback_history = {k: [str(v) for v in values] for k, values in safe_history.items()}
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(fallback_history, f, indent=2)


def train_model(
    model: tf.keras.Model,
    train_gen: Any,
    val_gen: Any,
    epochs: int = 30,
    steps_per_epoch: int | None = None,
    validation_steps: int | None = None,
) -> tf.keras.callbacks.History:
    """
    Train with callbacks, plot accuracy/loss curves, and return the Keras History object.
    Saves ``best_model.h5``, ``accuracy_plot.png``, and ``loss_plot.png`` in the current working directory.
    """
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath="best_model.weights.h5",
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
            save_weights_only=True,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            factor=0.2,
            patience=3,
        ),
    ]

    if getattr(train_gen, "samples", 0) == 0:
        raise ValueError("Training split is empty. Expected images under dataset/train/<class_name>/")
    if getattr(val_gen, "samples", 0) == 0:
        raise ValueError("Validation split is empty. Expected images under dataset/val/<class_name>/")

    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=epochs,
        steps_per_epoch=steps_per_epoch,
        validation_steps=validation_steps,
        callbacks=callbacks,
        workers=1,  # Safer default on Windows + tf.keras generators.
        use_multiprocessing=False,
    )

    if plt is not None:
        acc = history.history["accuracy"]
        val_acc = history.history["val_accuracy"]
        epochs_range = range(1, len(acc) + 1)

        plt.figure(figsize=(8, 5))
        plt.plot(epochs_range, acc, label="Training Accuracy")
        plt.plot(epochs_range, val_acc, label="Validation Accuracy")
        plt.xlabel("Epoch")
        plt.ylabel("Accuracy")
        plt.title("Training vs Validation Accuracy")
        plt.legend(loc="lower right")
        plt.tight_layout()
        plt.savefig("accuracy_plot.png", dpi=150)
        plt.close()

        loss = history.history["loss"]
        val_loss = history.history["val_loss"]

        plt.figure(figsize=(8, 5))
        plt.plot(epochs_range, loss, label="Training Loss")
        plt.plot(epochs_range, val_loss, label="Validation Loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("Training vs Validation Loss")
        plt.legend(loc="upper right")
        plt.tight_layout()
        plt.savefig("loss_plot.png", dpi=150)
        plt.close()
    else:
        print("matplotlib not installed; skipping plot generation.")

    return history


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Alzheimer's MRI 4-class model")
    p.add_argument(
        "--data_dir",
        type=str,
        required=True,
        help="Path to dataset_split folder (contains train/, val/, test/)",
    )
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--img_size", type=int, default=224)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--steps_per_epoch", type=int, default=None)
    p.add_argument("--validation_steps", type=int, default=None)
    p.add_argument("--output_dir", type=str, default="artifacts")
    p.add_argument("--model_name", type=str, default="alzheimer_mri_weights.h5")
    return p.parse_args()


def run(args: argparse.Namespace) -> None:
    img_size = (args.img_size, args.img_size)
    train_gen, val_gen, _ = get_data_generators(
        args.data_dir,
        target_size=img_size,
        batch_size=args.batch_size,
    )

    os.makedirs(args.output_dir, exist_ok=True)
    model = build_model()
    history = train_model(
        model,
        train_gen,
        val_gen,
        epochs=args.epochs,
        steps_per_epoch=args.steps_per_epoch,
        validation_steps=args.validation_steps,
    )

    history_path = os.path.join(args.output_dir, "history.json")
    save_history_safely(history, history_path)
    print(f"Saved training history to {history_path}")

    model_name = args.model_name
    if not model_name.lower().endswith(".h5"):
        model_name = f"{model_name}.h5"
    out_path = os.path.join(args.output_dir, model_name)
    # TF 2.10 + HDF5 can fail on full-model JSON serialization with application models.
    # Saving weights as .h5 is robust and still produces an HDF5 artifact.
    model.save_weights(out_path)
    print(f"Saved model weights to {out_path}")
    print(f"Classes (index order): {list(CLASS_NAMES)}")


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
