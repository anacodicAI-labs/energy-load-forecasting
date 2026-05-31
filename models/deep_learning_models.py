"""
Energy Load Forecasting — Deep Learning Models
=================================================
Tier 2: LSTM, CNN (1D), GRU
Built with TensorFlow/Keras.
"""

import logging

import numpy as np
from sklearn.preprocessing import MinMaxScaler

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════════
# Sequence Preparation Utilities
# ═══════════════════════════════════════════════════════════════════════════════

def create_sequences(
    X: np.ndarray, y: np.ndarray, lookback: int
) -> tuple[np.ndarray, np.ndarray]:
    """
    Create sliding-window sequences for time-series models.

    Parameters
    ----------
    X : np.ndarray of shape (n_samples, n_features)
    y : np.ndarray of shape (n_samples,)
    lookback : int — number of past timesteps to use

    Returns
    -------
    X_seq : np.ndarray of shape (n_sequences, lookback, n_features)
    y_seq : np.ndarray of shape (n_sequences,)
    """
    X_seq, y_seq = [], []
    for i in range(lookback, len(X)):
        X_seq.append(X[i - lookback : i])
        y_seq.append(y[i])

    return np.array(X_seq), np.array(y_seq)


class TimeSeriesScaler:
    """Wrapper around MinMaxScaler for features + target separately."""

    def __init__(self):
        self.feature_scaler = MinMaxScaler(feature_range=(0, 1))
        self.target_scaler = MinMaxScaler(feature_range=(0, 1))

    def fit_transform(self, X, y):
        X_scaled = self.feature_scaler.fit_transform(X)
        y_scaled = self.target_scaler.fit_transform(y.reshape(-1, 1)).ravel()
        return X_scaled, y_scaled

    def transform(self, X, y=None):
        X_scaled = self.feature_scaler.transform(X)
        if y is not None:
            y_scaled = self.target_scaler.transform(y.reshape(-1, 1)).ravel()
            return X_scaled, y_scaled
        return X_scaled

    def inverse_transform_y(self, y_scaled):
        return self.target_scaler.inverse_transform(
            y_scaled.reshape(-1, 1)
        ).ravel()


# ═══════════════════════════════════════════════════════════════════════════════
# 1. LSTM Model
# ═══════════════════════════════════════════════════════════════════════════════

class LSTMModel:
    """
    LSTM (Long Short-Term Memory) for energy load forecasting.

    Architecture:
        Input → LSTM(128) → Dropout → LSTM(64) → Dropout → Dense(32) → Dense(1)
    """

    def __init__(self, config: dict = None):
        self.cfg = config or {
            "units_1": 128,
            "units_2": 64,
            "dropout": 0.2,
            "epochs": 100,
            "batch_size": 16,
            "learning_rate": 0.001,
            "patience": 15,
        }
        self.model = None
        self.history = None

    def build(self, input_shape: tuple):
        """Build the LSTM architecture."""
        from tensorflow import keras
        from tensorflow.keras import layers

        model = keras.Sequential([
            layers.LSTM(
                self.cfg["units_1"],
                return_sequences=True,
                input_shape=input_shape,
            ),
            layers.Dropout(self.cfg["dropout"]),
            layers.LSTM(self.cfg["units_2"], return_sequences=False),
            layers.Dropout(self.cfg["dropout"]),
            layers.Dense(32, activation="relu"),
            layers.Dense(1),
        ])

        model.compile(
            optimizer=keras.optimizers.Adam(
                learning_rate=self.cfg["learning_rate"]
            ),
            loss="mse",
            metrics=["mae"],
        )

        self.model = model
        log.info(f"LSTM model built: {model.count_params()} parameters")
        model.summary(print_fn=log.info)

        return self

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        """Train the LSTM model with early stopping."""
        from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

        callbacks = [
            EarlyStopping(
                monitor="val_loss" if X_val is not None else "loss",
                patience=self.cfg["patience"],
                restore_best_weights=True,
                verbose=1,
            ),
            ReduceLROnPlateau(
                monitor="val_loss" if X_val is not None else "loss",
                factor=0.5,
                patience=7,
                min_lr=1e-6,
                verbose=1,
            ),
        ]

        validation_data = (X_val, y_val) if X_val is not None else None

        self.history = self.model.fit(
            X_train,
            y_train,
            epochs=self.cfg["epochs"],
            batch_size=self.cfg["batch_size"],
            validation_data=validation_data,
            callbacks=callbacks,
            verbose=1,
        )

        log.info(
            f"LSTM training complete: "
            f"{len(self.history.history['loss'])} epochs"
        )

        return self

    def predict(self, X) -> np.ndarray:
        """Generate predictions."""
        return self.model.predict(X, verbose=0).ravel()

    def save(self, path):
        """Save the model to disk."""
        self.model.save(path)
        log.info(f"LSTM model saved to {path}")


# ═══════════════════════════════════════════════════════════════════════════════
# 2. CNN Model (1D Convolutional)
# ═══════════════════════════════════════════════════════════════════════════════

class CNNModel:
    """
    1D Convolutional Neural Network for time-series pattern extraction.

    Architecture:
        Input → Conv1D(64) → MaxPool → Dropout
              → Conv1D(32) → MaxPool
              → Flatten → Dense(64) → Dense(1)
    """

    def __init__(self, config: dict = None):
        self.cfg = config or {
            "filters_1": 64,
            "filters_2": 32,
            "kernel_size": 3,
            "pool_size": 2,
            "dropout": 0.2,
            "epochs": 100,
            "batch_size": 16,
            "learning_rate": 0.001,
            "patience": 15,
        }
        self.model = None
        self.history = None

    def build(self, input_shape: tuple):
        """Build the 1D-CNN architecture."""
        from tensorflow import keras
        from tensorflow.keras import layers

        model = keras.Sequential([
            layers.Conv1D(
                self.cfg["filters_1"],
                kernel_size=self.cfg["kernel_size"],
                activation="relu",
                padding="same",
                input_shape=input_shape,
            ),
            layers.MaxPooling1D(pool_size=self.cfg["pool_size"]),
            layers.Dropout(self.cfg["dropout"]),
            layers.Conv1D(
                self.cfg["filters_2"],
                kernel_size=self.cfg["kernel_size"],
                activation="relu",
                padding="same",
            ),
            layers.MaxPooling1D(pool_size=self.cfg["pool_size"]),
            layers.Flatten(),
            layers.Dense(64, activation="relu"),
            layers.Dropout(self.cfg["dropout"]),
            layers.Dense(1),
        ])

        model.compile(
            optimizer=keras.optimizers.Adam(
                learning_rate=self.cfg["learning_rate"]
            ),
            loss="mse",
            metrics=["mae"],
        )

        self.model = model
        log.info(f"CNN model built: {model.count_params()} parameters")
        model.summary(print_fn=log.info)

        return self

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        """Train the CNN model."""
        from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

        callbacks = [
            EarlyStopping(
                monitor="val_loss" if X_val is not None else "loss",
                patience=self.cfg["patience"],
                restore_best_weights=True,
                verbose=1,
            ),
            ReduceLROnPlateau(
                monitor="val_loss" if X_val is not None else "loss",
                factor=0.5,
                patience=7,
                min_lr=1e-6,
                verbose=1,
            ),
        ]

        validation_data = (X_val, y_val) if X_val is not None else None

        self.history = self.model.fit(
            X_train,
            y_train,
            epochs=self.cfg["epochs"],
            batch_size=self.cfg["batch_size"],
            validation_data=validation_data,
            callbacks=callbacks,
            verbose=1,
        )

        log.info(f"CNN training complete: {len(self.history.history['loss'])} epochs")

        return self

    def predict(self, X) -> np.ndarray:
        return self.model.predict(X, verbose=0).ravel()

    def save(self, path):
        self.model.save(path)
        log.info(f"CNN model saved to {path}")


# ═══════════════════════════════════════════════════════════════════════════════
# 3. GRU Model
# ═══════════════════════════════════════════════════════════════════════════════

class GRUModel:
    """
    GRU (Gated Recurrent Unit) — lightweight LSTM alternative.

    Architecture:
        Input → GRU(128) → Dropout → GRU(64) → Dropout → Dense(32) → Dense(1)
    """

    def __init__(self, config: dict = None):
        self.cfg = config or {
            "units_1": 128,
            "units_2": 64,
            "dropout": 0.2,
            "epochs": 100,
            "batch_size": 16,
            "learning_rate": 0.001,
            "patience": 15,
        }
        self.model = None
        self.history = None

    def build(self, input_shape: tuple):
        """Build the GRU architecture."""
        from tensorflow import keras
        from tensorflow.keras import layers

        model = keras.Sequential([
            layers.GRU(
                self.cfg["units_1"],
                return_sequences=True,
                input_shape=input_shape,
            ),
            layers.Dropout(self.cfg["dropout"]),
            layers.GRU(self.cfg["units_2"], return_sequences=False),
            layers.Dropout(self.cfg["dropout"]),
            layers.Dense(32, activation="relu"),
            layers.Dense(1),
        ])

        model.compile(
            optimizer=keras.optimizers.Adam(
                learning_rate=self.cfg["learning_rate"]
            ),
            loss="mse",
            metrics=["mae"],
        )

        self.model = model
        log.info(f"GRU model built: {model.count_params()} parameters")
        model.summary(print_fn=log.info)

        return self

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        """Train the GRU model."""
        from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

        callbacks = [
            EarlyStopping(
                monitor="val_loss" if X_val is not None else "loss",
                patience=self.cfg["patience"],
                restore_best_weights=True,
                verbose=1,
            ),
            ReduceLROnPlateau(
                monitor="val_loss" if X_val is not None else "loss",
                factor=0.5,
                patience=7,
                min_lr=1e-6,
                verbose=1,
            ),
        ]

        validation_data = (X_val, y_val) if X_val is not None else None

        self.history = self.model.fit(
            X_train,
            y_train,
            epochs=self.cfg["epochs"],
            batch_size=self.cfg["batch_size"],
            validation_data=validation_data,
            callbacks=callbacks,
            verbose=1,
        )

        log.info(f"GRU training complete: {len(self.history.history['loss'])} epochs")

        return self

    def predict(self, X) -> np.ndarray:
        return self.model.predict(X, verbose=0).ravel()

    def save(self, path):
        self.model.save(path)
        log.info(f"GRU model saved to {path}")
