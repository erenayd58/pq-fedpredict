from tensorflow.keras import layers, models, optimizers


def build_model(seq_len=2048, n_channels=1, cfg=None):
    x_in = layers.Input(shape=(seq_len, n_channels))
    x = layers.Conv1D(
        cfg["cnn_filters"][0], cfg["cnn_kernels"][0], activation="relu", padding="same"
    )(x_in)
    x = layers.MaxPool1D(cfg["pool_sizes"][0])(x)
    x = layers.Conv1D(
        cfg["cnn_filters"][1], cfg["cnn_kernels"][1], activation="relu", padding="same"
    )(x)
    x = layers.MaxPool1D(cfg["pool_sizes"][1])(x)
    x = layers.Bidirectional(layers.LSTM(cfg["bilstm_units"], return_sequences=False))(
        x
    )
    x = layers.Dropout(cfg["dropout"])(x)
    out = layers.Dense(1, activation="sigmoid")(x)
    model = models.Model(x_in, out)
    model.compile(
        optimizer=optimizers.Adam(learning_rate=0.001),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model
