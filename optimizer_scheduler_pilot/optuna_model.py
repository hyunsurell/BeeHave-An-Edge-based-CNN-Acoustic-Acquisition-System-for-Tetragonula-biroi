"""Configurable, edge-conscious CNN for BeeHave Optuna search."""

from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import layers, models, regularizers


def build_tunable_cnn(
    *,
    input_shape: tuple[int, int, int],
    base_filters: int,
    num_blocks: int,
    convs_per_block: int,
    filter_growth: float,
    kernel_size: int,
    pooling: str,
    spatial_dropout: float,
    dense_units: int,
    dropout: float,
    l2_strength: float,
    optimizer_name: str,
    learning_rate: float,
    seed: int,
) -> tf.keras.Model:
    """Build a compact CNN whose training choices are supplied by Optuna."""
    tf.keras.utils.set_random_seed(seed)
    regularizer = regularizers.l2(l2_strength)
    inputs = layers.Input(shape=input_shape, name="log_mel_input")
    x = inputs
    for block in range(num_blocks):
        filters = min(128, int(round(base_filters * (filter_growth**block))))
        for conv_index in range(convs_per_block):
            x = layers.Conv2D(
                filters,
                kernel_size,
                padding="same",
                use_bias=False,
                kernel_initializer="he_normal",
                kernel_regularizer=regularizer,
                name=f"block{block + 1}_conv{conv_index + 1}",
            )(x)
            x = layers.BatchNormalization(name=f"block{block + 1}_bn{conv_index + 1}")(x)
            x = layers.ReLU(name=f"block{block + 1}_relu{conv_index + 1}")(x)
        if spatial_dropout > 0:
            x = layers.SpatialDropout2D(spatial_dropout, name=f"block{block + 1}_spatial_dropout")(x)
        pool_layer = layers.MaxPooling2D if pooling == "max" else layers.AveragePooling2D
        x = pool_layer(pool_size=2, name=f"block{block + 1}_{pooling}_pool")(x)

    x = layers.GlobalAveragePooling2D(name="global_average_pool")(x)
    x = layers.Dense(
        dense_units,
        use_bias=False,
        kernel_initializer="he_normal",
        kernel_regularizer=regularizer,
        name="dense",
    )(x)
    x = layers.BatchNormalization(name="dense_bn")(x)
    x = layers.ReLU(name="dense_relu")(x)
    x = layers.Dropout(dropout, seed=seed, name="dropout")(x)
    outputs = layers.Dense(1, activation="sigmoid", name="bee_probability")(x)
    model = models.Model(inputs, outputs, name="BeeHaveOptunaCNN")

    if optimizer_name == "adam":
        optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    elif optimizer_name == "rmsprop":
        optimizer = tf.keras.optimizers.RMSprop(learning_rate=learning_rate)
    else:
        raise ValueError(f"Unsupported optimizer: {optimizer_name}")

    model.compile(
        optimizer=optimizer,
        loss="binary_crossentropy",
        metrics=[
            tf.keras.metrics.BinaryAccuracy(name="accuracy"),
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
            tf.keras.metrics.AUC(name="roc_auc", curve="ROC", num_thresholds=1000),
            tf.keras.metrics.AUC(name="pr_auc", curve="PR", num_thresholds=1000),
        ],
    )
    return model
