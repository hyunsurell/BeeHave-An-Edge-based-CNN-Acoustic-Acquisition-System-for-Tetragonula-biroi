"""Controlled CNN used only for preprocessing ablation."""

from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import layers, models, regularizers


def build_ablation_cnn(input_shape=(128, 128, 1), seed=20261003) -> tf.keras.Model:
    tf.keras.utils.set_random_seed(seed)
    reg = regularizers.l2(1e-4)
    model = models.Sequential(
        [
            layers.Input(shape=input_shape, name="log_mel_input"),
            layers.Conv2D(16, 3, padding="same", activation="relu", kernel_initializer="he_normal", kernel_regularizer=reg),
            layers.BatchNormalization(),
            layers.MaxPooling2D(2),
            layers.Conv2D(32, 3, padding="same", activation="relu", kernel_initializer="he_normal", kernel_regularizer=reg),
            layers.BatchNormalization(),
            layers.MaxPooling2D(2),
            layers.Conv2D(64, 3, padding="same", activation="relu", kernel_initializer="he_normal", kernel_regularizer=reg),
            layers.BatchNormalization(),
            layers.GlobalAveragePooling2D(),
            layers.Dense(64, activation="relu", kernel_initializer="he_normal", kernel_regularizer=reg),
            layers.Dropout(0.30),
            layers.Dense(1, activation="sigmoid"),
        ],
        name="BeeHavePreprocessingAblationCNN",
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=[
            tf.keras.metrics.BinaryAccuracy(name="accuracy"),
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
            tf.keras.metrics.AUC(name="roc_auc", curve="ROC"),
            tf.keras.metrics.AUC(name="pr_auc", curve="PR"),
        ],
    )
    return model

