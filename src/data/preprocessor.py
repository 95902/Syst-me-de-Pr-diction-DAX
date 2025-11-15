"""Data preprocessing module for LSTM model."""

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from typing import Tuple, Optional, List
import pickle
from pathlib import Path
from src.utils.logger import log
from src.utils.config import config


class DataPreprocessor:
    """Preprocess data for LSTM training and prediction."""

    def __init__(self, sequence_length: Optional[int] = None):
        """
        Initialize data preprocessor.

        Args:
            sequence_length: Number of time steps for LSTM input.
                           If None, uses config value.
        """
        self.sequence_length = sequence_length or config.get(
            'preprocessing.sequence_length', 60
        )
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self.feature_columns: Optional[List[str]] = None
        self.target_column = 'Close'
        self.is_fitted = False

        log.info(f"DataPreprocessor initialized with sequence_length={self.sequence_length}")

    def fit_transform(
        self,
        df: pd.DataFrame,
        feature_columns: Optional[List[str]] = None,
        target_column: str = 'Close'
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Fit scaler and transform data for training.

        Steps:
        1. Select feature columns
        2. Handle missing values
        3. Fit MinMaxScaler (0-1)
        4. Transform data
        5. Create sequences
        6. Split train/val/test

        Args:
            df: DataFrame with features
            feature_columns: List of feature column names. If None, uses all numeric columns.
            target_column: Name of target column to predict

        Returns:
            Tuple of (X_train, y_train, X_val, y_val, X_test, y_test)
        """
        log.info("Fitting and transforming data...")

        # Handle missing values
        df_clean = self.handle_missing_values(df.copy())

        # Select feature columns
        if feature_columns is None:
            # Use all numeric columns
            self.feature_columns = df_clean.select_dtypes(include=[np.number]).columns.tolist()
        else:
            self.feature_columns = feature_columns

        self.target_column = target_column

        # Ensure target column is in features
        if self.target_column not in self.feature_columns:
            raise ValueError(f"Target column '{self.target_column}' not in feature columns")

        log.info(f"Using {len(self.feature_columns)} features: {self.feature_columns[:10]}...")

        # Extract features
        data = df_clean[self.feature_columns].values

        # Fit and transform scaler
        scaled_data = self.scaler.fit_transform(data)
        self.is_fitted = True

        log.info("Scaler fitted and data transformed")

        # Create sequences
        target_idx = self.feature_columns.index(self.target_column)
        X, y = self.create_sequences(scaled_data, target_column_index=target_idx)

        log.info(f"Created sequences: X shape={X.shape}, y shape={y.shape}")

        # Split data
        X_train, y_train, X_val, y_val, X_test, y_test = self.split_data(X, y)

        log.info(f"Data split - Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")

        return X_train, y_train, X_val, y_val, X_test, y_test

    def transform(
        self,
        df: pd.DataFrame,
        create_sequences: bool = True
    ) -> np.ndarray:
        """
        Transform new data using fitted scaler (for inference/prediction).

        Args:
            df: DataFrame with features
            create_sequences: Whether to create sequences

        Returns:
            Transformed data array

        Raises:
            RuntimeError: If scaler hasn't been fitted yet
        """
        if not self.is_fitted:
            raise RuntimeError("Scaler hasn't been fitted yet. Call fit_transform first.")

        # Handle missing values
        df_clean = self.handle_missing_values(df.copy())

        # Extract features
        data = df_clean[self.feature_columns].values

        # Transform
        scaled_data = self.scaler.transform(data)

        if create_sequences:
            # Create sequences (no target needed for prediction)
            X = []
            for i in range(self.sequence_length, len(scaled_data) + 1):
                X.append(scaled_data[i - self.sequence_length:i])

            return np.array(X)
        else:
            return scaled_data

    def create_sequences(
        self,
        data: np.ndarray,
        target_column_index: int = 3  # Close price default
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create sequences for LSTM.

        Each sequence contains sequence_length time steps and predicts
        the next day's close price.

        Args:
            data: Scaled data array (n_samples, n_features)
            target_column_index: Index of target column in features

        Returns:
            Tuple of (X, y) where:
            - X shape: (n_samples - seq_length, seq_length, n_features)
            - y shape: (n_samples - seq_length,)
        """
        X, y = [], []

        for i in range(self.sequence_length, len(data)):
            # Input: sequence_length previous time steps
            X.append(data[i - self.sequence_length:i])

            # Target: next day's close price
            y.append(data[i, target_column_index])

        X = np.array(X)
        y = np.array(y)

        return X, y

    def split_data(
        self,
        X: np.ndarray,
        y: np.ndarray,
        train_ratio: Optional[float] = None,
        val_ratio: Optional[float] = None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Split into train/validation/test sets.

        IMPORTANT: Time series split (no shuffle!)

        Args:
            X: Input sequences
            y: Target values
            train_ratio: Ratio of training data. If None, uses config.
            val_ratio: Ratio of validation data. If None, uses config.

        Returns:
            Tuple of (X_train, y_train, X_val, y_val, X_test, y_test)
        """
        train_ratio = train_ratio or config.get('preprocessing.train_ratio', 0.7)
        val_ratio = val_ratio or config.get('preprocessing.validation_ratio', 0.15)

        n_samples = len(X)
        train_end = int(n_samples * train_ratio)
        val_end = int(n_samples * (train_ratio + val_ratio))

        # Split (no shuffle for time series!)
        X_train = X[:train_end]
        y_train = y[:train_end]

        X_val = X[train_end:val_end]
        y_val = y[train_end:val_end]

        X_test = X[val_end:]
        y_test = y[val_end:]

        return X_train, y_train, X_val, y_val, X_test, y_test

    def inverse_transform_predictions(
        self,
        predictions: np.ndarray
    ) -> np.ndarray:
        """
        Convert normalized predictions back to original scale.

        Args:
            predictions: Normalized predictions (0-1 scale)

        Returns:
            Predictions in original scale
        """
        if not self.is_fitted:
            raise RuntimeError("Scaler hasn't been fitted yet")

        # Create array with same shape as training data
        target_idx = self.feature_columns.index(self.target_column)
        n_features = len(self.feature_columns)

        # Create dummy array for inverse transform
        dummy = np.zeros((len(predictions), n_features))
        dummy[:, target_idx] = predictions.flatten()

        # Inverse transform
        inverse = self.scaler.inverse_transform(dummy)

        # Extract target column
        return inverse[:, target_idx]

    def handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Handle missing values in DataFrame.

        Strategy:
        - Forward fill for price data
        - Interpolate for indicators
        - Drop if too many missing (>5%)

        Args:
            df: DataFrame to process

        Returns:
            DataFrame with handled missing values
        """
        # Check missing values
        missing_pct = df.isnull().sum() / len(df) * 100
        high_missing = missing_pct[missing_pct > 5]

        if not high_missing.empty:
            log.warning(f"Columns with >5% missing values: \n{high_missing}")

        # Forward fill (for price data)
        price_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
        for col in price_cols:
            if col in df.columns:
                df[col] = df[col].fillna(method='ffill')

        # Interpolate for indicators
        indicator_cols = [col for col in df.columns if col not in price_cols]
        for col in indicator_cols:
            if col in df.columns:
                df[col] = df[col].interpolate(method='linear', limit_direction='both')

        # Drop remaining NaN rows
        initial_len = len(df)
        df = df.dropna()
        dropped = initial_len - len(df)

        if dropped > 0:
            log.info(f"Dropped {dropped} rows with remaining NaN values")

        return df

    def detect_outliers(
        self,
        df: pd.DataFrame,
        columns: Optional[List[str]] = None,
        method: str = 'zscore',
        threshold: float = 3.0
    ) -> pd.Series:
        """
        Detect outliers in data.

        Args:
            df: DataFrame to check
            columns: Columns to check. If None, checks all numeric columns.
            method: Detection method ('zscore' or 'iqr')
            threshold: Threshold for detection

        Returns:
            Boolean Series indicating outlier rows
        """
        if columns is None:
            columns = df.select_dtypes(include=[np.number]).columns.tolist()

        outliers = pd.Series(False, index=df.index)

        for col in columns:
            if col not in df.columns:
                continue

            if method == 'zscore':
                z_scores = np.abs((df[col] - df[col].mean()) / df[col].std())
                col_outliers = z_scores > threshold

            elif method == 'iqr':
                Q1 = df[col].quantile(0.25)
                Q3 = df[col].quantile(0.75)
                IQR = Q3 - Q1
                col_outliers = (df[col] < Q1 - threshold * IQR) | (df[col] > Q3 + threshold * IQR)

            else:
                raise ValueError(f"Unknown method: {method}")

            outliers |= col_outliers

        return outliers

    def remove_outliers(
        self,
        df: pd.DataFrame,
        columns: Optional[List[str]] = None,
        method: str = 'zscore',
        threshold: float = 3.0,
        action: str = 'remove'
    ) -> pd.DataFrame:
        """
        Remove or cap outliers.

        Args:
            df: DataFrame to process
            columns: Columns to process
            method: Detection method
            threshold: Threshold for detection
            action: 'remove' to drop rows, 'cap' to cap values

        Returns:
            DataFrame with outliers handled
        """
        outliers = self.detect_outliers(df, columns, method, threshold)

        if action == 'remove':
            df_clean = df[~outliers].copy()
            log.info(f"Removed {outliers.sum()} outlier rows")
        elif action == 'cap':
            df_clean = df.copy()
            for col in columns or df.select_dtypes(include=[np.number]).columns:
                if col not in df.columns:
                    continue

                Q1 = df[col].quantile(0.25)
                Q3 = df[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - threshold * IQR
                upper_bound = Q3 + threshold * IQR

                df_clean[col] = df_clean[col].clip(lower_bound, upper_bound)

            log.info(f"Capped outliers in {len(columns or [])} columns")
        else:
            raise ValueError(f"Unknown action: {action}")

        return df_clean

    def save_scaler(self, path: str) -> None:
        """
        Save fitted scaler to file.

        Args:
            path: Path to save scaler
        """
        if not self.is_fitted:
            raise RuntimeError("Scaler hasn't been fitted yet")

        save_path = Path(path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        with open(save_path, 'wb') as f:
            pickle.dump({
                'scaler': self.scaler,
                'feature_columns': self.feature_columns,
                'target_column': self.target_column,
                'sequence_length': self.sequence_length
            }, f)

        log.info(f"Scaler saved to {save_path}")

    def load_scaler(self, path: str) -> None:
        """
        Load fitted scaler from file.

        Args:
            path: Path to load scaler from
        """
        with open(path, 'rb') as f:
            data = pickle.load(f)

        self.scaler = data['scaler']
        self.feature_columns = data['feature_columns']
        self.target_column = data['target_column']
        self.sequence_length = data['sequence_length']
        self.is_fitted = True

        log.info(f"Scaler loaded from {path}")

    def validate_preprocessed_data(
        self,
        X: np.ndarray,
        y: np.ndarray
    ) -> bool:
        """
        Validate preprocessed data.

        Checks:
        - No NaN or Inf
        - Correct shapes
        - Values in [0, 1] if normalized
        - Sequence length correct

        Args:
            X: Input sequences
            y: Target values

        Returns:
            True if valid, False otherwise
        """
        # Check for NaN or Inf
        if np.isnan(X).any() or np.isinf(X).any():
            log.error("X contains NaN or Inf values")
            return False

        if np.isnan(y).any() or np.isinf(y).any():
            log.error("y contains NaN or Inf values")
            return False

        # Check shapes
        if len(X.shape) != 3:
            log.error(f"X should be 3D, got shape {X.shape}")
            return False

        if len(y.shape) != 1:
            log.error(f"y should be 1D, got shape {y.shape}")
            return False

        if X.shape[0] != y.shape[0]:
            log.error(f"X and y have different number of samples: {X.shape[0]} vs {y.shape[0]}")
            return False

        # Check sequence length
        if X.shape[1] != self.sequence_length:
            log.error(f"X sequence length {X.shape[1]} != expected {self.sequence_length}")
            return False

        # Check value range (should be 0-1 for normalized data)
        if X.min() < -0.1 or X.max() > 1.1:
            log.warning(f"X values outside expected range [0, 1]: min={X.min()}, max={X.max()}")

        log.info("Preprocessed data validation passed")
        return True
