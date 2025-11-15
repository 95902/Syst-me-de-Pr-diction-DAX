"""Tests for technical indicators."""

import pytest
import pandas as pd
import numpy as np
from src.indicators.rsi import calculate_rsi
from src.indicators.macd import calculate_macd
from src.indicators.stochastic import calculate_stochastic
from src.indicators.moving_averages import calculate_sma, calculate_ema


@pytest.fixture
def sample_price_data():
    """Create sample price data for testing."""
    np.random.seed(42)
    dates = pd.date_range('2023-01-01', periods=100, freq='D')
    prices = 100 + np.cumsum(np.random.randn(100))
    return pd.Series(prices, index=dates, name='Close')


@pytest.fixture
def sample_ohlc_data():
    """Create sample OHLC data."""
    np.random.seed(42)
    dates = pd.date_range('2023-01-01', periods=100, freq='D')

    close = 100 + np.cumsum(np.random.randn(100))
    high = close + np.abs(np.random.randn(100))
    low = close - np.abs(np.random.randn(100))
    open_price = close + np.random.randn(100) * 0.5

    return pd.DataFrame({
        'Open': open_price,
        'High': high,
        'Low': low,
        'Close': close
    }, index=dates)


class TestRSI:
    """Test RSI indicator."""

    def test_rsi_calculation(self, sample_price_data):
        """Test basic RSI calculation."""
        rsi = calculate_rsi(sample_price_data, period=14)

        assert isinstance(rsi, pd.Series)
        assert len(rsi) == len(sample_price_data)
        assert rsi.min() >= 0
        assert rsi.max() <= 100

    def test_rsi_range(self, sample_price_data):
        """Test RSI values are in valid range."""
        rsi = calculate_rsi(sample_price_data, period=14)

        # Check non-NaN values
        valid_rsi = rsi.dropna()
        assert (valid_rsi >= 0).all()
        assert (valid_rsi <= 100).all()

    def test_rsi_different_periods(self, sample_price_data):
        """Test RSI with different periods."""
        rsi_14 = calculate_rsi(sample_price_data, period=14)
        rsi_20 = calculate_rsi(sample_price_data, period=20)

        assert len(rsi_14) == len(rsi_20)
        # Different periods should give slightly different results
        assert not rsi_14.equals(rsi_20)


class TestMACD:
    """Test MACD indicator."""

    def test_macd_calculation(self, sample_price_data):
        """Test basic MACD calculation."""
        macd_df = calculate_macd(sample_price_data)

        assert isinstance(macd_df, pd.DataFrame)
        assert 'macd' in macd_df.columns
        assert 'signal' in macd_df.columns
        assert 'histogram' in macd_df.columns
        assert len(macd_df) == len(sample_price_data)

    def test_macd_histogram(self, sample_price_data):
        """Test MACD histogram calculation."""
        macd_df = calculate_macd(sample_price_data)

        # Histogram should equal MACD - Signal
        calculated_hist = macd_df['macd'] - macd_df['signal']
        pd.testing.assert_series_equal(
            macd_df['histogram'],
            calculated_hist,
            check_names=False
        )

    def test_macd_custom_periods(self, sample_price_data):
        """Test MACD with custom periods."""
        macd_df = calculate_macd(
            sample_price_data,
            fast_period=10,
            slow_period=20,
            signal_period=5
        )

        assert not macd_df['macd'].isna().all()


class TestStochastic:
    """Test Stochastic Oscillator."""

    def test_stochastic_calculation(self, sample_ohlc_data):
        """Test basic stochastic calculation."""
        stoch_df = calculate_stochastic(
            sample_ohlc_data['High'],
            sample_ohlc_data['Low'],
            sample_ohlc_data['Close']
        )

        assert isinstance(stoch_df, pd.DataFrame)
        assert 'stoch_k' in stoch_df.columns
        assert 'stoch_d' in stoch_df.columns

    def test_stochastic_range(self, sample_ohlc_data):
        """Test stochastic values are in valid range."""
        stoch_df = calculate_stochastic(
            sample_ohlc_data['High'],
            sample_ohlc_data['Low'],
            sample_ohlc_data['Close']
        )

        # Check valid range (0-100)
        valid_k = stoch_df['stoch_k'].dropna()
        valid_d = stoch_df['stoch_d'].dropna()

        assert (valid_k >= 0).all()
        assert (valid_k <= 100).all()
        assert (valid_d >= 0).all()
        assert (valid_d <= 100).all()


class TestMovingAverages:
    """Test Moving Averages."""

    def test_sma_calculation(self, sample_price_data):
        """Test SMA calculation."""
        sma = calculate_sma(sample_price_data, period=20)

        assert isinstance(sma, pd.Series)
        assert len(sma) == len(sample_price_data)

    def test_ema_calculation(self, sample_price_data):
        """Test EMA calculation."""
        ema = calculate_ema(sample_price_data, period=20)

        assert isinstance(ema, pd.Series)
        assert len(ema) == len(sample_price_data)

    def test_sma_ema_difference(self, sample_price_data):
        """Test that SMA and EMA give different results."""
        sma = calculate_sma(sample_price_data, period=20)
        ema = calculate_ema(sample_price_data, period=20)

        # They should be different (EMA reacts faster)
        assert not sma.equals(ema)

    def test_ma_simple_case(self):
        """Test MA with simple known values."""
        data = pd.Series([1, 2, 3, 4, 5])
        sma_3 = calculate_sma(data, period=3)

        # SMA of last 3 values should be (3+4+5)/3 = 4
        assert sma_3.iloc[-1] == 4.0
