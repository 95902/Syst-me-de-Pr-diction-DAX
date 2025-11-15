"""LSTM model architecture for stock price prediction."""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, callbacks, Model
from typing import Tuple, Optional, Dict, Any, List
from pathlib import Path
from src.utils.logger import log
from src.utils.config import config
from src.utils.metrics import calculate_rmse, calculate_mae, calculate_mape


class LSTMModel:
    """LSTM neural network for time series prediction."""

    def __init__(self, config_dict: Optional[Dict[str, Any]] = None):
        """
        Initialize LSTM model.

        Args:
            config_dict: Configuration dictionary with model parameters.
                        If None, uses global config.
        """
        if config_dict is None:
            config_dict = {
                'architecture': config.get('model.architecture', {}),
                'training': config.get('model.training', {}),
                'callbacks': config.get('model.callbacks', {})
            }

        self.config = config_dict
        self.model: Optional[Model] = None
        self.history: Optional[keras.callbacks.History] = None
        self.input_shape: Optional[Tuple[int, int]] = None

        log.info("LSTMModel initialized with config")

    def build_model(
        self,
        input_shape: Tuple[int, int]
    ) -> Model:
        """
        Build LSTM architecture.

        Architecture:
        1. Input Layer: (sequence_length, n_features)
        2. LSTM Layer 1: units, return_sequences=True
        3. Dropout
        4. LSTM Layer 2: units, return_sequences=True
        5. Dropout
        6. LSTM Layer 3: units
        7. Dropout
        8. Dense: units, ReLU
        9. Output: 1 unit (price prediction)

        Args:
            input_shape: (sequence_length, n_features)

        Returns:
            Compiled Keras model
        """
        self.input_shape = input_shape
        sequence_length, n_features = input_shape

        log.info(f"Building LSTM model with input shape: {input_shape}")

        # Get architecture config
        arch_config = self.config.get('architecture', {})
        lstm_layers = arch_config.get('lstm_layers', [50, 50, 50])
        dropout_rate = arch_config.get('dropout_rate', 0.2)
        dense_units = arch_config.get('dense_units', 25)

        # Build model
        model = keras.Sequential(name='DAX_LSTM_Predictor')

        # Input layer
        model.add(layers.Input(shape=input_shape, name='input'))

        # LSTM layers
        for i, units in enumerate(lstm_layers[:-1]):
            model.add(layers.LSTM(
                units=units,
                return_sequences=True,
                name=f'lstm_{i+1}'
            ))
            model.add(layers.Dropout(dropout_rate, name=f'dropout_{i+1}'))

        # Last LSTM layer (no return_sequences)
        model.add(layers.LSTM(
            units=lstm_layers[-1],
            return_sequences=False,
            name=f'lstm_{len(lstm_layers)}'
        ))
        model.add(layers.Dropout(dropout_rate, name=f'dropout_{len(lstm_layers)}'))

        # Dense layer
        model.add(layers.Dense(dense_units, activation='relu', name='dense'))

        # Output layer
        model.add(layers.Dense(1, activation='linear', name='output'))

        # Compile model
        training_config = self.config.get('training', {})
        learning_rate = training_config.get('learning_rate', 0.001)
        optimizer = keras.optimizers.Adam(learning_rate=learning_rate)

        model.compile(
            optimizer=optimizer,
            loss='mse',
            metrics=['mae', self._rmse_metric]
        )

        self.model = model

        log.info(f"Model built successfully")
        log.info(f"Total parameters: {model.count_params():,}")

        return model

    @staticmethod
    def _rmse_metric(y_true, y_pred):
        """Custom RMSE metric for Keras."""
        return tf.sqrt(tf.reduce_mean(tf.square(y_pred - y_true)))

    def get_callbacks(
        self,
        checkpoint_path: str = "data/models/best_model.keras",
        log_dir: str = "logs/tensorboard"
    ) -> List[callbacks.Callback]:
        """
        Get training callbacks.

        Returns:
        - EarlyStopping: Stop when validation loss stops improving
        - ModelCheckpoint: Save best model
        - ReduceLROnPlateau: Reduce learning rate on plateau
        - CSVLogger: Log training history

        Args:
            checkpoint_path: Path to save best model
            log_dir: Directory for TensorBoard logs

        Returns:
            List of Keras callbacks
        """
        callback_config = self.config.get('callbacks', {})

        # Create directories
        Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)
        Path(log_dir).mkdir(parents=True, exist_ok=True)

        callback_list = []

        # Early Stopping
        es_config = callback_config.get('early_stopping', {})
        callback_list.append(callbacks.EarlyStopping(
            monitor=es_config.get('monitor', 'val_loss'),
            patience=es_config.get('patience', 15),
            restore_best_weights=es_config.get('restore_best_weights', True),
            verbose=1
        ))

        # Model Checkpoint
        mc_config = callback_config.get('model_checkpoint', {})
        callback_list.append(callbacks.ModelCheckpoint(
            filepath=checkpoint_path,
            monitor=mc_config.get('monitor', 'val_loss'),
            save_best_only=mc_config.get('save_best_only', True),
            verbose=1
        ))

        # Reduce LR on Plateau
        lr_config = callback_config.get('reduce_lr', {})
        callback_list.append(callbacks.ReduceLROnPlateau(
            monitor=lr_config.get('monitor', 'val_loss'),
            factor=lr_config.get('factor', 0.5),
            patience=lr_config.get('patience', 10),
            min_lr=lr_config.get('min_lr', 0.00001),
            verbose=1
        ))

        # CSV Logger
        csv_path = Path(checkpoint_path).parent / "training_history.csv"
        callback_list.append(callbacks.CSVLogger(
            str(csv_path),
            append=False
        ))

        # TensorBoard (optional)
        try:
            callback_list.append(callbacks.TensorBoard(
                log_dir=log_dir,
                histogram_freq=1
            ))
        except Exception as e:
            log.warning(f"TensorBoard callback not added: {e}")

        log.info(f"Created {len(callback_list)} callbacks")

        return callback_list

    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        epochs: Optional[int] = None,
        batch_size: Optional[int] = None,
        checkpoint_path: str = "data/models/best_model.keras",
        verbose: int = 1
    ) -> keras.callbacks.History:
        """
        Train the model.

        Args:
            X_train: Training input sequences
            y_train: Training targets
            X_val: Validation input sequences
            y_val: Validation targets
            epochs: Number of epochs. If None, uses config.
            batch_size: Batch size. If None, uses config.
            checkpoint_path: Path to save best model
            verbose: Verbosity level (0, 1, or 2)

        Returns:
            Training history
        """
        if self.model is None:
            raise RuntimeError("Model not built. Call build_model first.")

        training_config = self.config.get('training', {})
        epochs = epochs or training_config.get('epochs', 100)
        batch_size = batch_size or training_config.get('batch_size', 32)

        log.info(f"Starting training for {epochs} epochs with batch_size={batch_size}")
        log.info(f"Training samples: {len(X_train)}, Validation samples: {len(X_val)}")

        # Get callbacks
        callback_list = self.get_callbacks(checkpoint_path)

        # Train model
        self.history = self.model.fit(
            X_train,
            y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callback_list,
            verbose=verbose
        )

        log.info("Training completed")

        return self.history

    def evaluate(
        self,
        X_test: np.ndarray,
        y_test: np.ndarray
    ) -> Dict[str, float]:
        """
        Evaluate model on test set.

        Args:
            X_test: Test input sequences
            y_test: Test targets

        Returns:
            Dictionary with metrics: mse, mae, rmse, mape, directional_accuracy
        """
        if self.model is None:
            raise RuntimeError("Model not built")

        log.info(f"Evaluating model on {len(X_test)} test samples...")

        # Get predictions
        y_pred = self.model.predict(X_test, verbose=0).flatten()

        # Calculate metrics
        mse = np.mean((y_test - y_pred) ** 2)
        mae = calculate_mae(y_test, y_pred)
        rmse = calculate_rmse(y_test, y_pred)
        mape = calculate_mape(y_test, y_pred)

        # Directional accuracy
        direction_true = np.sign(np.diff(y_test))
        direction_pred = np.sign(np.diff(y_pred))
        directional_accuracy = np.mean(direction_true == direction_pred) * 100

        metrics = {
            'mse': float(mse),
            'mae': float(mae),
            'rmse': float(rmse),
            'mape': float(mape),
            'directional_accuracy': float(directional_accuracy)
        }

        log.info(f"Evaluation metrics: {metrics}")

        return metrics

    def predict(
        self,
        X: np.ndarray,
        batch_size: int = 32,
        verbose: int = 0
    ) -> np.ndarray:
        """
        Make predictions.

        Args:
            X: Input sequences
            batch_size: Batch size for prediction
            verbose: Verbosity level

        Returns:
            Predictions array
        """
        if self.model is None:
            raise RuntimeError("Model not built")

        predictions = self.model.predict(X, batch_size=batch_size, verbose=verbose)
        return predictions.flatten()

    def predict_with_uncertainty(
        self,
        X: np.ndarray,
        n_simulations: int = 100,
        dropout_rate: float = 0.1
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Make predictions with uncertainty estimation using Monte Carlo Dropout.

        Args:
            X: Input sequences
            n_simulations: Number of stochastic forward passes
            dropout_rate: Dropout rate for uncertainty estimation

        Returns:
            Tuple of (mean_predictions, std_predictions)
        """
        if self.model is None:
            raise RuntimeError("Model not built")

        log.info(f"Running {n_simulations} Monte Carlo simulations...")

        # Enable dropout during inference
        predictions = []
        for _ in range(n_simulations):
            pred = self.model(X, training=True)
            predictions.append(pred.numpy().flatten())

        predictions = np.array(predictions)

        mean_pred = predictions.mean(axis=0)
        std_pred = predictions.std(axis=0)

        return mean_pred, std_pred

    def save_model(self, path: str) -> None:
        """
        Save model to file.

        Args:
            path: Path to save model
        """
        if self.model is None:
            raise RuntimeError("Model not built")

        save_path = Path(path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        self.model.save(save_path)
        log.info(f"Model saved to {save_path}")

    def load_model(self, path: str) -> Model:
        """
        Load model from file.

        Args:
            path: Path to load model from

        Returns:
            Loaded model
        """
        self.model = keras.models.load_model(
            path,
            custom_objects={'_rmse_metric': self._rmse_metric}
        )

        # Extract input shape from model
        self.input_shape = tuple(self.model.input.shape[1:])

        log.info(f"Model loaded from {path}")
        log.info(f"Input shape: {self.input_shape}")

        return self.model

    def get_summary(self) -> str:
        """
        Get model summary as string.

        Returns:
            Model summary string
        """
        if self.model is None:
            return "Model not built yet"

        from io import StringIO
        stream = StringIO()
        self.model.summary(print_fn=lambda x: stream.write(x + '\n'))
        return stream.getvalue()

    def plot_training_history(self, save_path: Optional[str] = None):
        """
        Plot training history.

        Args:
            save_path: Optional path to save figure
        """
        if self.history is None:
            log.warning("No training history available")
            return

        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 1, figsize=(12, 8))

        # Loss plot
        axes[0].plot(self.history.history['loss'], label='Training Loss')
        axes[0].plot(self.history.history['val_loss'], label='Validation Loss')
        axes[0].set_title('Model Loss')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].legend()
        axes[0].grid(True)

        # MAE plot
        axes[1].plot(self.history.history['mae'], label='Training MAE')
        axes[1].plot(self.history.history['val_mae'], label='Validation MAE')
        axes[1].set_title('Model MAE')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('MAE')
        axes[1].legend()
        axes[1].grid(True)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            log.info(f"Training history plot saved to {save_path}")

        return fig
