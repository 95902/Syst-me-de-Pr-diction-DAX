"""Stochastic Oscillator indicator."""

import pandas as pd
import numpy as np
from typing import Tuple


def calculate_stochastic(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    k_period: int = 14,
    d_period: int = 3,
    smooth_k: int = 3
) -> pd.DataFrame:
    """
    Calculate Stochastic Oscillator (%K and %D).

    The Stochastic Oscillator is a momentum indicator comparing a closing price
    to its price range over a given time period.

    Formula:
        %K = (Close - Lowest Low) / (Highest High - Lowest Low) * 100
        %D = SMA(%K, d_period)

    Args:
        high: High prices series
        low: Low prices series
        close: Close prices series
        k_period: Period for %K calculation (default 14)
        d_period: Period for %D smoothing (default 3)
        smooth_k: Smoothing period for %K (default 3)

    Returns:
        DataFrame with columns: stoch_k, stoch_d
    """
    # Calculate lowest low and highest high over k_period
    lowest_low = low.rolling(window=k_period).min()
    highest_high = high.rolling(window=k_period).max()

    # Calculate raw %K
    stoch_k_raw = 100 * (close - lowest_low) / (highest_high - lowest_low)

    # Smooth %K
    stoch_k = stoch_k_raw.rolling(window=smooth_k).mean()

    # Calculate %D (signal line)
    stoch_d = stoch_k.rolling(window=d_period).mean()

    # Create result DataFrame
    result = pd.DataFrame(index=close.index)
    result['stoch_k'] = stoch_k
    result['stoch_d'] = stoch_d

    return result


def detect_stochastic_signals(
    stoch_df: pd.DataFrame,
    overbought: float = 80,
    oversold: float = 20
) -> pd.DataFrame:
    """
    Detect overbought/oversold signals from Stochastic Oscillator.

    Args:
        stoch_df: DataFrame with stoch_k and stoch_d columns
        overbought: Overbought threshold (default 80)
        oversold: Oversold threshold (default 20)

    Returns:
        DataFrame with signal information
    """
    signals = pd.DataFrame(index=stoch_df.index)

    k_value = stoch_df['stoch_k']
    d_value = stoch_df['stoch_d']

    # Determine zone
    signals['zone'] = 'neutral'
    signals.loc[k_value > overbought, 'zone'] = 'overbought'
    signals.loc[k_value < oversold, 'zone'] = 'oversold'

    # Detect crossovers
    signals['crossover'] = 'none'
    k_above_d = k_value > d_value
    prev_k_above_d = k_above_d.shift(1)

    signals.loc[(k_above_d) & (~prev_k_above_d), 'crossover'] = 'bullish'
    signals.loc[(~k_above_d) & (prev_k_above_d), 'crossover'] = 'bearish'

    # Strong signals: crossover in extreme zones
    signals['strong_signal'] = False
    signals.loc[
        (signals['crossover'] == 'bullish') & (k_value < oversold),
        'strong_signal'
    ] = True
    signals.loc[
        (signals['crossover'] == 'bearish') & (k_value > overbought),
        'strong_signal'
    ] = True

    return signals


def get_stochastic_interpretation(
    stoch_k: float,
    stoch_d: float
) -> Tuple[str, str]:
    """
    Get interpretation of Stochastic values.

    Args:
        stoch_k: Current %K value
        stoch_d: Current %D value

    Returns:
        Tuple of (signal, description)
    """
    # Check zones
    if stoch_k > 80:
        zone = "overbought"
    elif stoch_k < 20:
        zone = "oversold"
    else:
        zone = "neutral"

    # Check %K vs %D
    if stoch_k > stoch_d:
        momentum = "bullish momentum"
    elif stoch_k < stoch_d:
        momentum = "bearish momentum"
    else:
        momentum = "neutral momentum"

    # Generate description
    if zone == "overbought" and stoch_k < stoch_d:
        signal = "sell"
        description = f"Overbought with bearish crossover - consider selling"
    elif zone == "oversold" and stoch_k > stoch_d:
        signal = "buy"
        description = f"Oversold with bullish crossover - consider buying"
    elif zone == "overbought":
        signal = "caution"
        description = f"Overbought - potential reversal"
    elif zone == "oversold":
        signal = "opportunity"
        description = f"Oversold - potential bounce"
    else:
        signal = "neutral"
        description = f"Neutral zone with {momentum}"

    return signal, description


def detect_stochastic_divergence(
    price: pd.Series,
    stoch_df: pd.DataFrame,
    window: int = 20
) -> pd.DataFrame:
    """
    Find divergences between price and Stochastic.

    Args:
        price: Price series
        stoch_df: DataFrame with Stochastic data
        window: Window for finding local extrema

    Returns:
        DataFrame with divergence signals
    """
    divergences = pd.DataFrame(index=price.index)
    divergences['divergence'] = 'none'

    stoch_k = stoch_df['stoch_k']

    # Find local minima and maxima
    price_min = price.rolling(window=window, center=True).min() == price
    price_max = price.rolling(window=window, center=True).max() == price
    stoch_min = stoch_k.rolling(window=window, center=True).min() == stoch_k
    stoch_max = stoch_k.rolling(window=window, center=True).max() == stoch_k

    # Detect bullish divergence
    for i in range(window, len(price) - window):
        if price_min.iloc[i]:
            prev_lows = price_min.iloc[max(0, i - window * 2):i]
            if prev_lows.any():
                prev_low_idx = prev_lows[prev_lows].index[-1]

                if (price.iloc[i] < price.loc[prev_low_idx] and
                    stoch_k.iloc[i] > stoch_k.loc[prev_low_idx]):
                    divergences.iloc[i, 0] = 'bullish'

    # Detect bearish divergence
    for i in range(window, len(price) - window):
        if price_max.iloc[i]:
            prev_highs = price_max.iloc[max(0, i - window * 2):i]
            if prev_highs.any():
                prev_high_idx = prev_highs[prev_highs].index[-1]

                if (price.iloc[i] > price.loc[prev_high_idx] and
                    stoch_k.iloc[i] < stoch_k.loc[prev_high_idx]):
                    divergences.iloc[i, 0] = 'bearish'

    return divergences
