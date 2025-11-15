"""Moving Average Convergence Divergence (MACD) indicator."""

import pandas as pd
import numpy as np
from typing import Tuple


def calculate_macd(
    data: pd.Series,
    fast_period: int = 12,
    slow_period: int = 26,
    signal_period: int = 9
) -> pd.DataFrame:
    """
    Calculate MACD, Signal line, and Histogram.

    MACD is a trend-following momentum indicator that shows the relationship
    between two moving averages of a security's price.

    Formula:
        MACD Line = EMA(fast) - EMA(slow)
        Signal Line = EMA(MACD, signal_period)
        Histogram = MACD - Signal

    Args:
        data: Price series (usually Close prices)
        fast_period: Fast EMA period (default 12)
        slow_period: Slow EMA period (default 26)
        signal_period: Signal line EMA period (default 9)

    Returns:
        DataFrame with columns: macd, signal, histogram
    """
    # Calculate EMAs
    ema_fast = data.ewm(span=fast_period, adjust=False).mean()
    ema_slow = data.ewm(span=slow_period, adjust=False).mean()

    # Calculate MACD line
    macd_line = ema_fast - ema_slow

    # Calculate signal line
    signal_line = macd_line.ewm(span=signal_period, adjust=False).mean()

    # Calculate histogram
    histogram = macd_line - signal_line

    # Create result DataFrame
    result = pd.DataFrame(index=data.index)
    result['macd'] = macd_line
    result['signal'] = signal_line
    result['histogram'] = histogram

    return result


def detect_macd_crossovers(macd_df: pd.DataFrame) -> pd.DataFrame:
    """
    Detect bullish/bearish crossovers in MACD.

    Bullish crossover: MACD crosses above Signal (buy signal)
    Bearish crossover: MACD crosses below Signal (sell signal)

    Args:
        macd_df: DataFrame with macd and signal columns

    Returns:
        DataFrame with crossover signals
    """
    signals = pd.DataFrame(index=macd_df.index)

    # Calculate difference
    diff = macd_df['macd'] - macd_df['signal']
    prev_diff = diff.shift(1)

    # Detect crossovers
    signals['crossover'] = 'none'
    signals.loc[(diff > 0) & (prev_diff <= 0), 'crossover'] = 'bullish'
    signals.loc[(diff < 0) & (prev_diff >= 0), 'crossover'] = 'bearish'

    # Calculate crossover strength based on histogram magnitude
    signals['strength'] = abs(macd_df['histogram'])

    return signals


def detect_macd_divergence(
    price: pd.Series,
    macd_df: pd.DataFrame,
    window: int = 20
) -> pd.DataFrame:
    """
    Find divergences between price and MACD.

    Args:
        price: Price series
        macd_df: DataFrame with MACD data
        window: Window for finding local extrema

    Returns:
        DataFrame with divergence signals
    """
    divergences = pd.DataFrame(index=price.index)
    divergences['divergence'] = 'none'

    macd = macd_df['macd']

    # Find local minima and maxima
    price_min = price.rolling(window=window, center=True).min() == price
    price_max = price.rolling(window=window, center=True).max() == price
    macd_min = macd.rolling(window=window, center=True).min() == macd
    macd_max = macd.rolling(window=window, center=True).max() == macd

    # Detect bullish divergence
    for i in range(window, len(price) - window):
        if price_min.iloc[i]:
            prev_lows = price_min.iloc[max(0, i - window * 2):i]
            if prev_lows.any():
                prev_low_idx = prev_lows[prev_lows].index[-1]

                if (price.iloc[i] < price.loc[prev_low_idx] and
                    macd.iloc[i] > macd.loc[prev_low_idx]):
                    divergences.iloc[i, 0] = 'bullish'

    # Detect bearish divergence
    for i in range(window, len(price) - window):
        if price_max.iloc[i]:
            prev_highs = price_max.iloc[max(0, i - window * 2):i]
            if prev_highs.any():
                prev_high_idx = prev_highs[prev_highs].index[-1]

                if (price.iloc[i] > price.loc[prev_high_idx] and
                    macd.iloc[i] < macd.loc[prev_high_idx]):
                    divergences.iloc[i, 0] = 'bearish'

    return divergences


def get_macd_signal(macd_df: pd.DataFrame) -> Tuple[str, float]:
    """
    Get current MACD signal and strength.

    Args:
        macd_df: DataFrame with MACD data

    Returns:
        Tuple of (signal, strength)
    """
    latest = macd_df.iloc[-1]

    macd_value = latest['macd']
    signal_value = latest['signal']
    histogram = latest['histogram']

    # Determine signal
    if macd_value > signal_value and histogram > 0:
        signal = 'bullish'
    elif macd_value < signal_value and histogram < 0:
        signal = 'bearish'
    else:
        signal = 'neutral'

    # Calculate strength based on histogram magnitude
    strength = min(abs(histogram) * 10, 100)  # Scale to 0-100

    return signal, strength


def detect_zero_line_cross(macd_df: pd.DataFrame) -> pd.Series:
    """
    Detect when MACD crosses the zero line.

    Crossing above zero is bullish, below is bearish.

    Args:
        macd_df: DataFrame with MACD data

    Returns:
        Series with zero-line cross signals
    """
    macd = macd_df['macd']
    prev_macd = macd.shift(1)

    signals = pd.Series('none', index=macd.index)
    signals[(macd > 0) & (prev_macd <= 0)] = 'bullish'
    signals[(macd < 0) & (prev_macd >= 0)] = 'bearish'

    return signals
