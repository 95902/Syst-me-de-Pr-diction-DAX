"""Tests for data preprocessor."""

import pytest
import pandas as pd
import numpy as np
from src.data.preprocessor import DataPreprocessor


@pytest.fixture
def sample_data():
    """Create sample data for testing."""
    np.random.seed(42)
    dates = pd.date_range('2023-01-01', periods=200, freq='D')

    df = pd.DataFrame({
        'Open': 100 + np.cumsum(np.random.randn(200)),
        'High': 102 + np.cumsum(np.random.randn(200)),
        'Low': 98 + np.cumsum(np.random.randn(200)),
        'Close': 100 + np.cumsum(np.random.randn(200)),
        'Volume': np.random.randint(1000000, 10000000, 200)
    }, index=dates)

    return df


class TestDataPreprocessor:
    """Test DataPreprocessor class."""

    def test_initialization(self):
        """Test preprocessor initialization."""
        preprocessor = DataPreprocessor(sequence_length=60)

        assert preprocessor.sequence_length == 60
        assert preprocessor.scaler is not None
        assert not preprocessor.is_fitted

    def test_fit_transform(self, sample_data):
        """Test fit_transform method."""
        preprocessor = DataPreprocessor(sequence_length=60)

        X_train, y_train, X_val, y_val, X_test, y_test = preprocessor.fit_transform(
            sample_data
        )

        # Check shapes
        assert len(X_train.shape) == 3  # (samples, sequence_length, features)
        assert len(y_train.shape) == 1  # (samples,)
        assert X_train.shape[1] == 60  # sequence_length
        assert X_train.shape[2] == len(sample_data.columns)  # n_features

        # Check that preprocessor is fitted
        assert preprocessor.is_fitted

        # Check data splits sum to total
        total_samples = len(X_train) + len(X_val) + len(X_test)
        expected_samples = len(sample_data) - preprocessor.sequence_length
        assert total_samples == expected_samples

    def test_create_sequences(self, sample_data):
        """Test sequence creation."""
        preprocessor = DataPreprocessor(sequence_length=10)

        # Fit scaler first
        data_scaled = preprocessor.scaler.fit_transform(sample_data.values)
        preprocessor.is_fitted = True

        X, y = preprocessor.create_sequences(data_scaled, target_column_index=3)

        # Check shapes
        assert X.shape[0] == len(sample_data) - 10
        assert X.shape[1] == 10  # sequence_length
        assert X.shape[2] == len(sample_data.columns)
        assert y.shape[0] == len(sample_data) - 10

    def test_handle_missing_values(self, sample_data):
        """Test missing value handling."""
        # Add some missing values
        data_with_nan = sample_data.copy()
        data_with_nan.iloc[10:15, 0] = np.nan

        preprocessor = DataPreprocessor()
        cleaned = preprocessor.handle_missing_values(data_with_nan)

        # Should have no NaN values
        assert not cleaned.isna().any().any()

    def test_detect_outliers(self, sample_data):
        """Test outlier detection."""
        preprocessor = DataPreprocessor()

        outliers = preprocessor.detect_outliers(sample_data, method='zscore', threshold=3.0)

        assert isinstance(outliers, pd.Series)
        assert len(outliers) == len(sample_data)
        assert outliers.dtype == bool

    def test_inverse_transform(self, sample_data):
        """Test inverse transform of predictions."""
        preprocessor = DataPreprocessor(sequence_length=60)

        X_train, y_train, X_val, y_val, X_test, y_test = preprocessor.fit_transform(
            sample_data
        )

        # Inverse transform y_test
        y_original = preprocessor.inverse_transform_predictions(y_test)

        # Check that values are in reasonable range
        assert y_original.min() > 0  # Prices should be positive
        assert len(y_original) == len(y_test)

    def test_validate_preprocessed_data(self, sample_data):
        """Test validation of preprocessed data."""
        preprocessor = DataPreprocessor(sequence_length=60)

        X_train, y_train, X_val, y_val, X_test, y_test = preprocessor.fit_transform(
            sample_data
        )

        # Should be valid
        assert preprocessor.validate_preprocessed_data(X_train, y_train)

        # Test invalid data (NaN)
        X_invalid = X_train.copy()
        X_invalid[0, 0, 0] = np.nan
        assert not preprocessor.validate_preprocessed_data(X_invalid, y_train)

    def test_scaler_persistence(self, sample_data, tmp_path):
        """Test saving and loading scaler."""
        preprocessor = DataPreprocessor(sequence_length=60)

        # Fit and save
        X_train, y_train, _, _, _, _ = preprocessor.fit_transform(sample_data)

        scaler_path = tmp_path / "scaler.pkl"
        preprocessor.save_scaler(str(scaler_path))

        # Load in new preprocessor
        preprocessor2 = DataPreprocessor()
        preprocessor2.load_scaler(str(scaler_path))

        # Check that loaded preprocessor has same config
        assert preprocessor2.sequence_length == preprocessor.sequence_length
        assert preprocessor2.feature_columns == preprocessor.feature_columns
        assert preprocessor2.is_fitted
