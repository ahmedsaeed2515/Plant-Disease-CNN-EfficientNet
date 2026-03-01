"""Build EfficientNet-based model architecture."""

import tensorflow as tf
from tensorflow.keras import layers, models


def build_efficientnet_b4(input_shape=(380, 380, 3), num_classes=38, base_trainable=False, dropout_rate=0.5):
    """Constructs an EfficientNetB4 model with a custom classification head.

    Args:
        input_shape (tuple): shape of the input tensor.
        num_classes (int): number of output classes.
        base_trainable (bool): whether to unfreeze the EfficientNet base.
        dropout_rate (float): dropout rate applied before the final dense layer.

    Returns:
        tf.keras.Model: compiled model instance (not yet compiled by default).
    """

    # Load EfficientNetB4 base pretrained on ImageNet
    base_model = tf.keras.applications.EfficientNetB4(
        include_top=False,
        weights="imagenet",
        input_shape=input_shape,
        pooling=None,
    )
    base_model.trainable = base_trainable

    inputs = layers.Input(shape=input_shape)
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(dropout_rate, name="dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="efficientnetb4_custom")
    return model


if __name__ == "__main__":
    # quick sanity check
    model = build_efficientnet_b4()
    model.summary()
