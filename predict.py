"""
Run inference on one or more MRI images.
"""

from __future__ import annotations

import argparse
import os
from typing import Tuple

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from data_loader import CLASS_NAMES
from model import build_model


def predict_single_image(image_path: str, model_path: str) -> Tuple[str, float]:
    """
    Load weights from ``.h5`` (saved via ``model.save_weights``), classify one image, show the result,
    and return ``(predicted_class_name, confidence_percent)``.

    Image is resized to (224, 224), RGB. Pixel values stay in [0, 255] float32 to match training
    (ImageDataGenerator without rescale + EfficientNet application preprocessing).
    """
    class_names = list(CLASS_NAMES)

    if not os.path.isfile(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")
    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"Model weights not found: {model_path}")

    img = tf.keras.utils.load_img(image_path, target_size=(224, 224), color_mode="rgb")
    # img_to_array: float32 in [0, 255] — same range as training generators
    arr = tf.keras.utils.img_to_array(img)
    batch = np.expand_dims(arr, axis=0).astype(np.float32)

    model = build_model(num_classes=4, print_summary=False)
    model.load_weights(model_path)

    probs = model.predict(batch, verbose=0)[0]
    idx = int(np.argmax(probs))
    pred_name = class_names[idx]
    confidence_pct = float(probs[idx] * 100.0)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(arr / 255.0)
    ax.axis("off")
    ax.set_title(f"{pred_name}\nConfidence: {confidence_pct:.2f}%", fontsize=12)
    plt.tight_layout()
    # Non-interactive backends (e.g. Agg) cannot display; avoid noisy warnings.
    if matplotlib.get_backend().lower() != "agg":
        plt.show()
    else:
        plt.close(fig)

    return pred_name, confidence_pct


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Predict class for MRI image(s)")
    p.add_argument(
        "--model_path",
        type=str,
        default=os.path.join("artifacts", "alzheimer_mri_weights.h5"),
        help="Path to saved weights (.h5), e.g. artifacts/alzheimer_mri_weights.h5 or best_model.weights.h5",
    )
    p.add_argument(
        "--image",
        type=str,
        action="append",
        dest="images",
        help="Path to image (repeat --image for multiple)",
    )
    return p.parse_args()


def run(args: argparse.Namespace) -> None:
    if not args.images:
        raise SystemExit("Provide at least one --image path")

    for image_path in args.images:
        pred_name, confidence_pct = predict_single_image(image_path, args.model_path)
        print(f"{image_path}")
        print(f"Predicted Class: {pred_name}")
        print(f"Confidence: {confidence_pct:.2f}%")


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
