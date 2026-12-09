"""Dense autoencoder of the DCASE 2020 Task 2 baseline.

640 -> 128 x4 -> 8 -> 128 x4 -> 640, each hidden Dense followed by
BatchNorm and ReLU. TensorFlow is imported only here, so the feature and
scoring code runs without it.
"""


def build_autoencoder(input_dim, hidden=128, n_hidden=4, bottleneck=8):
    from tensorflow import keras

    x = inp = keras.Input(shape=(input_dim,))
    for units in [hidden] * n_hidden + [bottleneck] + [hidden] * n_hidden:
        x = keras.layers.Dense(units)(x)
        x = keras.layers.BatchNormalization()(x)
        x = keras.layers.Activation("relu")(x)
    out = keras.layers.Dense(input_dim)(x)
    return keras.Model(inp, out, name="dense_autoencoder")


def keras_reconstructor(model, batch_size=4096):
    """Wrap a Keras model as the `reconstruct` callable used by scoring."""

    def reconstruct(vectors):
        return model.predict(vectors, batch_size=batch_size, verbose=0)

    return reconstruct
