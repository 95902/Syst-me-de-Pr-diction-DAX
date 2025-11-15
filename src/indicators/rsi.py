"""Relative Strength Index (RSI) indicator."""

import pandas as pd
import numpy as np
from typing import Tuple


def calculate_rsi(
    data: pd.Series,
    period: int = 14
) -> pd.Series:
    """
    Calculate Relative Strength Index (RSI).

    The RSI measures the magnitude of recent price changes to evaluate
    overbought or oversold conditions.

    Formula:
        RSI = 100 - (100 / (1 + RS))
        RS = Average Gain / Average Loss over period

    Args:
        data: Price series (usually Close prices)
        period: Look-back period for RSI calculation (default 14)

    Returns:
        Series with RSI values (0-100)
    """
    # Calculate price changes
    delta = data.diff()

    # Separate gains and losses
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)

    # Calculate average gain and loss using Wilder's smoothing method
    avg_gain = gain.ewm(com=period - 1, min_periods=period).mean()
    avg_loss = loss.ewm(com=period - 1, min_periods=period).mean()

    # Calculate RS and RSI
    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))

    return rsi


def detect_rsi_signals(
    rsi: pd.Series,
    overbought: float = 70,
    oversold: float = 30
) -> pd.DataFrame:
    """
    Detect overbought/oversold signals from RSI.

    Args:
        rsi: RSI series
        overbought: Overbought threshold (default 70)
        oversold: Oversold threshold (default 30)

    Returns:
        DataFrame with columns:
        - signal: 'overbought', 'oversold', 'neutral'
        - strength: Signal strength (0-100)
    """
    signals = pd.DataFrame(index=rsi.index)

    # Determine signal type
    signals['signal'] = 'neutral'
    signals.loc[rsi > overbought, 'signal'] = 'overbought'
    signals.loc[rsi < oversold, 'signal'] = 'oversold'

    # Calculate signal strength (distance from neutral 50)
    signals['strength'] = abs(rsi - 50) * 2  # Scale to 0-100

    return signals


def find_rsi_divergence(
    price: pd.Series,
    rsi: pd.Series,
    window: int = 20
) -> pd.DataFrame:
    """
    Find bullish/bearish divergences between price and RSI.

    Bullish divergence: Price makes lower low, RSI makes higher low
    Bearish divergence: Price makes higher high, RSI makes lower high

    Args:
        price: Price series
        rsi: RSI series
        window: Window for finding local extrema

    Returns:
        DataFrame with divergence signals
    """
    divergences = pd.DataFrame(index=price.index)
    divergences['divergence'] = 'none'

    # Find local minima and maxima for both price and RSI
    price_min = price.rolling(window=window, center=True).min() == price
    price_max = price.rolling(window=window, center=True).max() == price
    rsi_min = rsi.rolling(window=window, center=True).min() == rsi
    rsi_max = rsi.rolling(window=window, center=True).max() == rsi

    # Detect bullish divergence (at price lows)
    for i in range(window, len(price) - window):
        if price_min.iloc[i]:
            # Find previous low
            prev_lows = price_min.iloc[max(0, i - window * 2):i]
            if prev_lows.any():
                prev_low_idx = prev_lows[prev_lows].index[-1]

                # Check if price lower but RSI higher
                if (price.iloc[i] < price.loc[prev_low_idx] and
                    rsi.iloc[i] > rsi.loc[prev_low_idx]):
                    divergences.iloc[i, divergences.columns.get_loc('divergence')] = 'bullish'

    # Detect bearish divergence (at price highs)
    for i in range(window, len(price) - window):
        if price_max.iloc[i]:
            # Find previous high
            prev_highs = price_max.iloc[max(0, i - window * 2):i]
            if prev_highs.any():
                prev_high_idx = prev_highs[prev_highs].index[-1]

                # Check if price higher but RSI lower
                if (price.iloc[i] > price.loc[prev_high_idx] and
                    rsi.iloc[i] < rsi.loc[prev_high_idx]):
                    divergences.iloc[i, divergences.columns.get_loc('divergence')] = 'bearish'

    return divergences


def get_rsi_interpretation(rsi_value: float) -> Tuple[str, str]:
    """
    Get interpretation of RSI value.

    Args:
        rsi_value: Current RSI value

    Returns:
        Tuple of (status, description)
    """
    if rsi_value >= 70:
        return "overbought", "Strong selling pressure expected"
    elif rsi_value >= 60:
        return "moderately_overbought", "Approaching overbought territory"
    elif rsi_value >= 40:
        return "neutral", "No clear signal"
    elif rsi_value >= 30:
        return "moderately_oversold", "Approaching oversold territory"
    else:
        return "oversold", "Strong buying pressure expected"
