"""
Load and preprocess Alzheimer's MRI images for 4-class classification.
Expects folder names: MildDemented, ModerateDemented, NonDemented, VeryMildDemented.
"""

from __future__ import annotations

import os
import random
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import splitfolders
import tensorflow as tf
from PIL import Image
from tensorflow.keras.preprocessing.image import ImageDataGenerator

CLASS_NAMES = (
    "MildDemented",
    "ModerateDemented",
    "NonDemented",
    "VeryMildDemented",
)
NUM_CLASSES = len(CLASS_NAMES)


def _class_indices() -> dict[str, int]:
    return {name: i for i, name in enumerate(CLASS_NAMES)}


_IMAGE_EXTENSIONS = (
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp",
    ".gif",
    ".tif",
    ".tiff",
    ".webp",
)


def _is_image_file(filename: str) -> bool:
    return os.path.splitext(filename)[1].lower() in _IMAGE_EXTENSIONS


def _resolve_augmented_root(dataset_path: str) -> str:
    """Use AugmentedAlzheimerDataset if present under dataset_path, else dataset_path."""
    dataset_path = os.path.abspath(dataset_path)
    nested = os.path.join(dataset_path, "AugmentedAlzheimerDataset")
    if os.path.isdir(nested):
        return nested
    return dataset_path


def _class_name_from_walk_dir(root: str, dirpath: str) -> Optional[str]:
    """Return which CLASS_NAMES folder this dirpath belongs to (via os.walk), if any."""
    rel = os.path.relpath(dirpath, root)
    if rel == ".":
        return None
    parts = os.path.normpath(rel).split(os.sep)
    for name in CLASS_NAMES:
        if name in parts:
            return name
    return None


def explore_dataset(dataset_path: str, sample_seed: int = 42) -> None:
    """
    Walk AugmentedAlzheimerDataset (or the given folder), summarize class counts,
    plot distribution and sample grids, and report mean image dimensions.
    """
    root = _resolve_augmented_root(dataset_path)
    if not os.path.isdir(root):
        raise FileNotFoundError(f"Dataset path does not exist or is not a directory: {root}")

    counts: Dict[str, int] = {c: 0 for c in CLASS_NAMES}
    paths_by_class: Dict[str, List[str]] = {c: [] for c in CLASS_NAMES}
    widths: List[int] = []
    heights: List[int] = []

    for dirpath, _, filenames in os.walk(root):
        class_name = _class_name_from_walk_dir(root, dirpath)
        if class_name is None:
            continue
        for fname in filenames:
            if not _is_image_file(fname):
                continue
            full_path = os.path.join(dirpath, fname)
            counts[class_name] += 1
            paths_by_class[class_name].append(full_path)
            try:
                with Image.open(full_path) as im:
                    w, h = im.size
                widths.append(w)
                heights.append(h)
            except OSError:
                continue

    total = sum(counts.values())
    print(f"Root explored: {root}")
    for c in CLASS_NAMES:
        print(f"  {c}: {counts[c]}")
    print(f"  Total images: {total}")

    if widths:
        avg_w = float(np.mean(widths))
        avg_h = float(np.mean(heights))
        print(
            f"Average image dimensions (width x height): {avg_w:.2f} x {avg_h:.2f} pixels "
            f"(n={len(widths)} images opened successfully)",
        )
    else:
        print("Average image dimensions: N/A (no readable images found)")

    # Bar chart: class distribution
    fig_bar, ax_bar = plt.subplots(figsize=(10, 5))
    x = list(CLASS_NAMES)
    y = [counts[c] for c in CLASS_NAMES]
    ax_bar.bar(x, y, color="steelblue", edgecolor="black", linewidth=0.5)
    ax_bar.set_xlabel("Class")
    ax_bar.set_ylabel("Image count")
    ax_bar.set_title("Class distribution")
    ax_bar.tick_params(axis="x", rotation=25)
    fig_bar.tight_layout()

    # Grid: 4 classes x 5 samples
    random.seed(sample_seed)
    fig_grid, axes = plt.subplots(len(CLASS_NAMES), 5, figsize=(14, 10))
    fig_grid.suptitle("Sample images per class (5 each)", fontsize=12)

    for row, class_name in enumerate(CLASS_NAMES):
        pool = paths_by_class[class_name]
        k = min(5, len(pool))
        samples = random.sample(pool, k) if k else []

        for col in range(5):
            ax = axes[row, col]
            ax.axis("off")
            if col < len(samples):
                try:
                    with Image.open(samples[col]) as im:
                        arr = np.asarray(im.convert("RGB"))
                    ax.imshow(arr)
                except OSError:
                    ax.text(0.5, 0.5, "unreadable", ha="center", va="center", transform=ax.transAxes)
            if col == 0:
                ax.set_ylabel(class_name, fontsize=9, rotation=90, labelpad=8)

    fig_grid.tight_layout()
    plt.show()


def clean_dataset(dataset_path: str, log_filename: str = "data_issues.log") -> None:
    """
    Validate all images under the four class folders with PIL. Problems are appended
    to data_issues.log; no files are deleted.
    """
    root = _resolve_augmented_root(dataset_path)
    if not os.path.isdir(root):
        raise FileNotFoundError(f"Dataset path does not exist or is not a directory: {root}")

    log_path = os.path.abspath(log_filename)
    size_to_paths: Dict[int, List[str]] = {}
    total_valid = 0
    total_issues = 0

    with open(log_path, "w", encoding="utf-8") as log:
        log.write(f"clean_dataset — {datetime.now().isoformat()}\n")
        log.write(f"root: {root}\n")
        log.write("(Files are never deleted; issues are recorded only.)\n\n")

        for class_name in CLASS_NAMES:
            class_dir = os.path.join(root, class_name)
            if not os.path.isdir(class_dir):
                log.write(f"[MISSING_FOLDER] {class_dir}\n\n")
                continue

            for dirpath, _, filenames in os.walk(class_dir):
                for fname in filenames:
                    if not _is_image_file(fname):
                        continue
                    full_path = os.path.join(dirpath, fname)

                    try:
                        with Image.open(full_path) as im:
                            im.load()
                            _ = im.convert("RGB")
                    except OSError as e:
                        log.write(f"[UNREADABLE] {full_path}\n  {e}\n\n")
                        total_issues += 1
                        continue
                    except ValueError as e:
                        log.write(f"[RGB_CONVERSION_FAILED] {full_path}\n  {e}\n\n")
                        total_issues += 1
                        continue
                    except Exception as e:
                        log.write(f"[OPEN_ERROR] {full_path}\n  {e}\n\n")
                        total_issues += 1
                        continue

                    total_valid += 1
                    try:
                        file_size = os.path.getsize(full_path)
                    except OSError as e:
                        log.write(f"[STAT_FAILED] {full_path}\n  {e}\n\n")
                        continue
                    size_to_paths.setdefault(file_size, []).append(full_path)

        duplicate_files = 0
        for file_size, paths in sorted(size_to_paths.items(), key=lambda x: -len(x[1])):
            if len(paths) < 2:
                continue
            duplicate_files += len(paths) - 1
            log.write(
                f"[POTENTIAL_DUPLICATES] same file size {file_size} bytes — {len(paths)} files:\n",
            )
            for p in paths:
                log.write(f"  {p}\n")
            log.write("\n")

        log.write("--- end of report ---\n")

    print(f"Wrote issues to: {log_path} (no files were deleted)")
    print(f"Total valid: {total_valid}")
    print(f"Total removed: {total_issues}")
    print(f"Total duplicates found: {duplicate_files}")


def _count_images_in_tree(dir_path: str) -> int:
    """Count image files under dir_path (recursive)."""
    if not os.path.isdir(dir_path):
        return 0
    n = 0
    for _, _, filenames in os.walk(dir_path):
        for fname in filenames:
            if _is_image_file(fname):
                n += 1
    return n


def split_data(source_dir: str, output_dir: str, seed: int = 42) -> None:
    """
    Split AugmentedAlzheimerDataset (class subfolders) into train/val/test using splitfolders.
    Ratio 80% / 10% / 10%. Writes to ``output_dir/dataset_split/`` with class structure preserved.
    """
    input_root = _resolve_augmented_root(source_dir)
    if not os.path.isdir(input_root):
        raise FileNotFoundError(f"Source path does not exist or is not a directory: {input_root}")

    ensure_class_folders(input_root)

    out_root = os.path.join(os.path.abspath(output_dir), "dataset_split")
    os.makedirs(out_root, exist_ok=True)

    splitfolders.ratio(
        input_root,
        output=out_root,
        seed=seed,
        ratio=(0.8, 0.1, 0.1),
        group_prefix=None,
        move=False,
    )

    split_names = ("train", "val", "test")
    print(f"Split written to: {out_root}")
    for split in split_names:
        print(f"  [{split}]")
        for class_name in CLASS_NAMES:
            class_dir = os.path.join(out_root, split, class_name)
            count = _count_images_in_tree(class_dir)
            print(f"    {class_name}: {count}")


def get_data_generators(
    split_dir: str,
    target_size: Tuple[int, int] = (224, 224),
    batch_size: int = 32,
) -> Tuple[Any, Any, Any]:
    """
    Build Keras ``ImageDataGenerator`` iterators for train/val/test under ``split_dir``
    (expects ``train/``, ``val/``, ``test/`` with class subfolders).

    Training uses augmentation; validation and test use rescaling only.
    """
    root = os.path.abspath(split_dir)
    train_dir = os.path.join(root, "train")
    val_dir = os.path.join(root, "val")
    test_dir = os.path.join(root, "test")
    for path, label in (
        (train_dir, "train"),
        (val_dir, "val"),
        (test_dir, "test"),
    ):
        if not os.path.isdir(path):
            raise FileNotFoundError(f"Missing {label} directory: {path}")
        # Validate expected class folders early to avoid confusing flow_from_directory errors.
        ensure_class_folders(path)

    train_datagen = ImageDataGenerator(
        horizontal_flip=True,
        zoom_range=0.1,
        rotation_range=10,
    )
    # Keep raw [0,255] image scale for EfficientNet application models.
    val_test_datagen = ImageDataGenerator()

    train_gen = train_datagen.flow_from_directory(
        train_dir,
        target_size=target_size,
        batch_size=batch_size,
        class_mode="categorical",
    )
    val_gen = val_test_datagen.flow_from_directory(
        val_dir,
        target_size=target_size,
        batch_size=batch_size,
        class_mode="categorical",
        shuffle=False,
    )
    test_gen = val_test_datagen.flow_from_directory(
        test_dir,
        target_size=target_size,
        batch_size=batch_size,
        class_mode="categorical",
        shuffle=False,
    )

    return train_gen, val_gen, test_gen


def image_dataset_from_directory(
    data_dir: str,
    img_size: Tuple[int, int] = (224, 224),
    batch_size: int = 32,
    validation_split: Optional[float] = None,
    subset: Optional[str] = None,
    seed: int = 42,
    shuffle: bool = True,
) -> tf.data.Dataset:
    """
    Build a tf.data.Dataset from a directory of class subfolders.
    If validation_split is set, use subset 'training' or 'validation'.
    """
    return tf.keras.utils.image_dataset_from_directory(
        data_dir,
        labels="inferred",
        label_mode="categorical",
        class_names=list(CLASS_NAMES),
        color_mode="rgb",
        batch_size=batch_size,
        image_size=img_size,
        shuffle=shuffle,
        seed=seed,
        validation_split=validation_split,
        subset=subset,
    )


def load_train_val(
    train_dir: str,
    img_size: Tuple[int, int] = (224, 224),
    batch_size: int = 32,
    validation_split: float = 0.2,
    seed: int = 42,
) -> Tuple[tf.data.Dataset, tf.data.Dataset]:
    """Load training and validation datasets from a single directory (with val split)."""
    train_ds = image_dataset_from_directory(
        train_dir,
        img_size=img_size,
        batch_size=batch_size,
        validation_split=validation_split,
        subset="training",
        seed=seed,
    )
    val_ds = image_dataset_from_directory(
        train_dir,
        img_size=img_size,
        batch_size=batch_size,
        validation_split=validation_split,
        subset="validation",
        seed=seed,
    )
    return train_ds, val_ds


def load_directory(
    data_dir: str,
    img_size: Tuple[int, int] = (224, 224),
    batch_size: int = 32,
    shuffle: bool = False,
    seed: int = 42,
) -> tf.data.Dataset:
    """Load all images from a directory (e.g. separate test folder)."""
    return image_dataset_from_directory(
        data_dir,
        img_size=img_size,
        batch_size=batch_size,
        validation_split=None,
        shuffle=shuffle,
        seed=seed,
    )


def preprocess_rescale(dataset: tf.data.Dataset) -> tf.data.Dataset:
    """Normalize pixel values to [0, 1]."""
    normalization = tf.keras.layers.Rescaling(1.0 / 255.0)

    def _norm(x, y):
        return normalization(x), y

    return dataset.map(_norm, num_parallel_calls=tf.data.AUTOTUNE)


def configure_for_performance(
    dataset: tf.data.Dataset,
    shuffle: bool = True,
    buffer_size: int = 1000,
) -> tf.data.Dataset:
    """Cache, optionally shuffle, and prefetch."""
    dataset = dataset.cache()
    if shuffle:
        dataset = dataset.shuffle(buffer_size)
    return dataset.prefetch(tf.data.AUTOTUNE)


def split_dataset_note() -> str:
    """Instructions for using splitfolders (run once on raw data)."""
    return (
        "Example: splitfolders --ratio .8 .1 .1 --output ./data_split "
        "--input ./raw_class_folders --seed 42"
    )


def ensure_class_folders(data_dir: str) -> None:
    """Raise if expected class subfolders are missing."""
    missing = [c for c in CLASS_NAMES if not os.path.isdir(os.path.join(data_dir, c))]
    if missing:
        raise FileNotFoundError(
            f"Missing class folders under {data_dir}: {missing}. "
            f"Expected: {list(CLASS_NAMES)}"
        )
