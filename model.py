"""
CNN model for 4-class Alzheimer's MRI image classification.
"""

from __future__ import annotations

import tensorflow as tf


def build_model(num_classes: int = 4, print_summary: bool = True) -> tf.keras.Model:
    """
    EfficientNetB0 backbone (ImageNet weights), frozen, with a small classification head.
    Expects RGB inputs in [0, 255] from the data generator.
    Avoids Lambda preprocessing so .h5 serialization is stable on TF 2.10.
    """
    base_model = tf.keras.applications.EfficientNetB0(
        include_top=False,
        weights="imagenet",
        input_shape=(224, 224, 3),
    )
    base_model.trainable = False

    inputs = tf.keras.Input(shape=(224, 224, 3))
    # EfficientNetB0 already includes preprocessing in the application graph.
    x = base_model(inputs, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(256, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.4)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)

    model = tf.keras.Model(inputs, outputs, name="alzheimer_efficientnet_b0")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    if print_summary:
        model.summary()
    return model


def compile_model(
    model: tf.keras.Model,
    learning_rate: float = 1e-3,
) -> tf.keras.Model:
    """Re-compile an existing model (optional; ``build_model`` already compiles)."""
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
