"""Feature engineering module for calculating all technical indicators."""

import pandas as pd
from typing import Optional, Dict, Any
from src.indicators.rsi import calculate_rsi
from src.indicators.macd import calculate_macd
from src.indicators.stochastic import calculate_stochastic
from src.indicators.moving_averages import (
    calculate_multiple_smas,
    calculate_multiple_emas
)
from src.utils.logger import log
from src.utils.config import config


class FeatureEngineer:
    """Engineer features from raw OHLCV data."""

    def __init__(self, config_dict: Optional[Dict[str, Any]] = None):
        """
        Initialize feature engineer.

        Args:
            config_dict: Optional configuration dictionary.
                        If None, uses global config.
        """
        self.config = config_dict or {
            'rsi': config.get('indicators.rsi', {}),
            'macd': config.get('indicators.macd', {}),
            'stochastic': config.get('indicators.stochastic', {}),
            'moving_averages': config.get('indicators.moving_averages', {})
        }

    def calculate_all_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate all technical indicators and add to DataFrame.

        Args:
            df: DataFrame with OHLCV data

        Returns:
            DataFrame with added indicator columns
        """
        log.info("Calculating technical indicators...")

        # Make a copy to avoid modifying original
        df_features = df.copy()

        # RSI
        rsi_period = self.config.get('rsi', {}).get('period', 14)
        df_features['RSI'] = calculate_rsi(df['Close'], period=rsi_period)

        # MACD
        macd_config = self.config.get('macd', {})
        macd_df = calculate_macd(
            df['Close'],
            fast_period=macd_config.get('fast_period', 12),
            slow_period=macd_config.get('slow_period', 26),
            signal_period=macd_config.get('signal_period', 9)
        )
        df_features['MACD'] = macd_df['macd']
        df_features['MACD_Signal'] = macd_df['signal']
        df_features['MACD_Hist'] = macd_df['histogram']

        # Stochastic
        stoch_config = self.config.get('stochastic', {})
        stoch_df = calculate_stochastic(
            df['High'],
            df['Low'],
            df['Close'],
            k_period=stoch_config.get('k_period', 14),
            d_period=stoch_config.get('d_period', 3),
            smooth_k=stoch_config.get('smooth_k', 3)
        )
        df_features['Stoch_K'] = stoch_df['stoch_k']
        df_features['Stoch_D'] = stoch_df['stoch_d']

        # Moving Averages
        ma_config = self.config.get('moving_averages', {})
        sma_periods = ma_config.get('sma_periods', [20, 50, 200])
        ema_periods = ma_config.get('ema_periods', [12, 26])

        # SMAs
        sma_df = calculate_multiple_smas(df['Close'], sma_periods)
        for col in sma_df.columns:
            df_features[col] = sma_df[col]

        # EMAs
        ema_df = calculate_multiple_emas(df['Close'], ema_periods)
        for col in ema_df.columns:
            df_features[col] = ema_df[col]

        # Additional price-based features
        df_features = self._add_price_features(df_features)

        # Volume features
        df_features = self._add_volume_features(df_features)

        # Time features
        df_features = self._add_time_features(df_features)

        log.info(f"Added {len(df_features.columns) - len(df.columns)} indicator features")

        return df_features

    def _add_price_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add price-based features.

        Args:
            df: DataFrame with OHLCV data

        Returns:
            DataFrame with added price features
        """
        # Daily returns
        df['Returns'] = df['Close'].pct_change()

        # Log returns
        df['Log_Returns'] = pd.np.log(df['Close'] / df['Close'].shift(1))

        # High-Low spread
        df['HL_Spread'] = (df['High'] - df['Low']) / df['Low']

        # Close position within day's range
        df['Close_Position'] = (df['Close'] - df['Low']) / (df['High'] - df['Low'])

        # Volatility (20-day rolling std of returns)
        df['Volatility'] = df['Returns'].rolling(window=20).std()

        # Average True Range (ATR)
        df['ATR'] = self._calculate_atr(df)

        # Price change (absolute and percentage)
        df['Price_Change'] = df['Close'].diff()
        df['Price_Change_Pct'] = df['Price_Change'] / df['Close'].shift(1) * 100

        # Distance from highs/lows
        df['Distance_From_High'] = (df['High'].rolling(window=52).max() - df['Close']) / df['Close']
        df['Distance_From_Low'] = (df['Close'] - df['Low'].rolling(window=52).min()) / df['Close']

        return df

    def _add_volume_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add volume-based features.

        Args:
            df: DataFrame with volume data

        Returns:
            DataFrame with added volume features
        """
        # Volume change
        df['Volume_Change'] = df['Volume'].pct_change()

        # Volume moving average
        df['Volume_MA20'] = df['Volume'].rolling(window=20).mean()

        # Relative volume
        df['Relative_Volume'] = df['Volume'] / df['Volume_MA20']

        # On-Balance Volume (OBV)
        df['OBV'] = (df['Volume'] * (~df['Close'].diff().le(0) * 2 - 1)).cumsum()

        # Volume-Price Trend
        df['VPT'] = (df['Volume'] * df['Returns']).cumsum()

        return df

    def _add_time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add time-based features.

        Args:
            df: DataFrame with datetime index

        Returns:
            DataFrame with added time features
        """
        # Day of week (0=Monday, 4=Friday)
        df['DayOfWeek'] = df.index.dayofweek

        # Month
        df['Month'] = df.index.month

        # Quarter
        df['Quarter'] = df.index.quarter

        # Day of month
        df['DayOfMonth'] = df.index.day

        # Week of year
        df['WeekOfYear'] = df.index.isocalendar().week.astype(int)

        # Cyclical encoding for month (to preserve circular nature)
        df['Month_Sin'] = pd.np.sin(2 * pd.np.pi * df['Month'] / 12)
        df['Month_Cos'] = pd.np.cos(2 * pd.np.pi * df['Month'] / 12)

        # Cyclical encoding for day of week
        df['DayOfWeek_Sin'] = pd.np.sin(2 * pd.np.pi * df['DayOfWeek'] / 5)
        df['DayOfWeek_Cos'] = pd.np.cos(2 * pd.np.pi * df['DayOfWeek'] / 5)

        return df

    def _calculate_atr(
        self,
        df: pd.DataFrame,
        period: int = 14
    ) -> pd.Series:
        """
        Calculate Average True Range (ATR).

        Args:
            df: DataFrame with OHLC data
            period: ATR period

        Returns:
            Series with ATR values
        """
        high = df['High']
        low = df['Low']
        close = df['Close']

        tr1 = high - low
        tr2 = abs(high - close.shift())
        tr3 = abs(low - close.shift())

        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr = tr.rolling(window=period).mean()

        return atr

    def get_feature_importance_names(self) -> list:
        """
        Get list of feature names for model training.

        Returns:
            List of feature column names
        """
        # Core price features
        core_features = ['Open', 'High', 'Low', 'Close', 'Volume']

        # Technical indicators
        indicators = [
            'RSI', 'MACD', 'MACD_Signal', 'MACD_Hist',
            'Stoch_K', 'Stoch_D',
            'SMA_20', 'SMA_50', 'SMA_200',
            'EMA_12', 'EMA_26'
        ]

        # Price features
        price_features = [
            'Returns', 'Log_Returns', 'HL_Spread',
            'Close_Position', 'Volatility', 'ATR',
            'Price_Change', 'Price_Change_Pct'
        ]

        # Volume features
        volume_features = [
            'Volume_Change', 'Volume_MA20', 'Relative_Volume',
            'OBV', 'VPT'
        ]

        # Time features (excluding cyclical encodings for simplicity)
        time_features = [
            'DayOfWeek', 'Month', 'Quarter'
        ]

        return core_features + indicators + price_features + volume_features + time_features


def calculate_all_indicators(
    df: pd.DataFrame,
    config_dict: Optional[Dict[str, Any]] = None
) -> pd.DataFrame:
    """
    Convenience function to calculate all indicators.

    Args:
        df: DataFrame with OHLCV data
        config_dict: Optional configuration dictionary

    Returns:
        DataFrame with all indicators
    """
    engineer = FeatureEngineer(config_dict)
    return engineer.calculate_all_indicators(df)
