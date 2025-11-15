"""Moving Averages indicators."""

import pandas as pd
import numpy as np
from typing import List, Tuple


def calculate_sma(data: pd.Series, period: int) -> pd.Series:
    """
    Calculate Simple Moving Average (SMA).

    SMA is the unweighted mean of the previous n data points.

    Args:
        data: Price series
        period: Number of periods for SMA

    Returns:
        Series with SMA values
    """
    return data.rolling(window=period).mean()


def calculate_ema(data: pd.Series, period: int) -> pd.Series:
    """
    Calculate Exponential Moving Average (EMA).

    EMA gives more weight to recent prices.

    Args:
        data: Price series
        period: Number of periods for EMA

    Returns:
        Series with EMA values
    """
    return data.ewm(span=period, adjust=False).mean()


def calculate_wma(data: pd.Series, period: int) -> pd.Series:
    """
    Calculate Weighted Moving Average (WMA).

    WMA assigns linearly increasing weights to recent prices.

    Args:
        data: Price series
        period: Number of periods for WMA

    Returns:
        Series with WMA values
    """
    weights = np.arange(1, period + 1)

    def weighted_mean(x):
        if len(x) < period:
            return np.nan
        return np.sum(weights * x) / np.sum(weights)

    return data.rolling(window=period).apply(weighted_mean, raw=True)


def calculate_multiple_smas(
    data: pd.Series,
    periods: List[int]
) -> pd.DataFrame:
    """
    Calculate multiple SMAs at once.

    Args:
        data: Price series
        periods: List of periods to calculate

    Returns:
        DataFrame with SMA columns
    """
    result = pd.DataFrame(index=data.index)

    for period in periods:
        result[f'SMA_{period}'] = calculate_sma(data, period)

    return result


def calculate_multiple_emas(
    data: pd.Series,
    periods: List[int]
) -> pd.DataFrame:
    """
    Calculate multiple EMAs at once.

    Args:
        data: Price series
        periods: List of periods to calculate

    Returns:
        DataFrame with EMA columns
    """
    result = pd.DataFrame(index=data.index)

    for period in periods:
        result[f'EMA_{period}'] = calculate_ema(data, period)

    return result


def detect_ma_crossover(
    short_ma: pd.Series,
    long_ma: pd.Series
) -> pd.Series:
    """
    Detect moving average crossovers.

    Args:
        short_ma: Short-term moving average
        long_ma: Long-term moving average

    Returns:
        Series with crossover signals:
        - 1: Bullish crossover (short crosses above long)
        - -1: Bearish crossover (short crosses below long)
        - 0: No crossover
    """
    signals = pd.Series(0, index=short_ma.index)

    # Current and previous positions
    short_above = short_ma > long_ma
    prev_short_above = short_above.shift(1)

    # Bullish crossover (Golden Cross)
    signals[short_above & ~prev_short_above] = 1

    # Bearish crossover (Death Cross)
    signals[~short_above & prev_short_above] = -1

    return signals


def detect_golden_death_cross(
    data: pd.Series,
    short_period: int = 50,
    long_period: int = 200
) -> pd.DataFrame:
    """
    Detect Golden Cross and Death Cross signals.

    Golden Cross: Short MA crosses above long MA (bullish)
    Death Cross: Short MA crosses below long MA (bearish)

    Args:
        data: Price series
        short_period: Short MA period (default 50)
        long_period: Long MA period (default 200)

    Returns:
        DataFrame with cross signals
    """
    sma_short = calculate_sma(data, short_period)
    sma_long = calculate_sma(data, long_period)

    signals = pd.DataFrame(index=data.index)
    signals['SMA_short'] = sma_short
    signals['SMA_long'] = sma_long

    crossover = detect_ma_crossover(sma_short, sma_long)

    signals['signal'] = 'none'
    signals.loc[crossover == 1, 'signal'] = 'golden_cross'
    signals.loc[crossover == -1, 'signal'] = 'death_cross'

    # Calculate distance between MAs (convergence/divergence)
    signals['ma_distance'] = ((sma_short - sma_long) / sma_long * 100)

    return signals


def get_ma_trend(
    price: float,
    sma_20: float,
    sma_50: float,
    sma_200: float
) -> Tuple[str, str]:
    """
    Determine trend based on price position relative to moving averages.

    Args:
        price: Current price
        sma_20: 20-period SMA
        sma_50: 50-period SMA
        sma_200: 200-period SMA

    Returns:
        Tuple of (trend, description)
    """
    # Count how many MAs price is above
    above_count = sum([
        price > sma_20,
        price > sma_50,
        price > sma_200
    ])

    if above_count == 3:
        trend = "strong_bullish"
        description = "Price above all major MAs - strong uptrend"
    elif above_count == 2:
        trend = "bullish"
        description = "Price above most MAs - uptrend"
    elif above_count == 1:
        trend = "bearish"
        description = "Price below most MAs - downtrend"
    else:
        trend = "strong_bearish"
        description = "Price below all major MAs - strong downtrend"

    return trend, description


def calculate_ma_ribbon(
    data: pd.Series,
    periods: List[int] = [10, 20, 30, 40, 50]
) -> pd.DataFrame:
    """
    Calculate MA ribbon (multiple MAs for trend visualization).

    Args:
        data: Price series
        periods: List of MA periods

    Returns:
        DataFrame with multiple MA columns
    """
    ribbon = pd.DataFrame(index=data.index)

    for period in periods:
        ribbon[f'MA_{period}'] = calculate_ema(data, period)

    return ribbon


def detect_ma_support_resistance(
    price: pd.Series,
    ma: pd.Series,
    tolerance: float = 0.02
) -> pd.DataFrame:
    """
    Detect when price bounces off MA (support/resistance).

    Args:
        price: Price series
        ma: Moving average series
        tolerance: Price distance tolerance (default 2%)

    Returns:
        DataFrame with support/resistance signals
    """
    signals = pd.DataFrame(index=price.index)

    # Calculate distance from MA
    distance = (price - ma) / ma

    # Price near MA
    near_ma = abs(distance) < tolerance

    # Price bounces (changes direction near MA)
    price_change = price.diff()
    direction_change = np.sign(price_change) != np.sign(price_change.shift(1))

    signals['bounce'] = near_ma & direction_change
    signals['type'] = 'none'

    # Support: price was below MA and bounces up
    signals.loc[signals['bounce'] & (distance < 0) & (price_change > 0), 'type'] = 'support'

    # Resistance: price was above MA and bounces down
    signals.loc[signals['bounce'] & (distance > 0) & (price_change < 0), 'type'] = 'resistance'

    return signals
