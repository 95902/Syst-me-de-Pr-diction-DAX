"""Technical indicators package."""

from src.indicators.rsi import (
    calculate_rsi,
    detect_rsi_signals,
    find_rsi_divergence,
    get_rsi_interpretation
)

from src.indicators.macd import (
    calculate_macd,
    detect_macd_crossovers,
    detect_macd_divergence,
    get_macd_signal,
    detect_zero_line_cross
)

from src.indicators.stochastic import (
    calculate_stochastic,
    detect_stochastic_signals,
    get_stochastic_interpretation,
    detect_stochastic_divergence
)

from src.indicators.moving_averages import (
    calculate_sma,
    calculate_ema,
    calculate_wma,
    calculate_multiple_smas,
    calculate_multiple_emas,
    detect_ma_crossover,
    detect_golden_death_cross,
    get_ma_trend,
    calculate_ma_ribbon,
    detect_ma_support_resistance
)

__all__ = [
    # RSI
    'calculate_rsi',
    'detect_rsi_signals',
    'find_rsi_divergence',
    'get_rsi_interpretation',
    # MACD
    'calculate_macd',
    'detect_macd_crossovers',
    'detect_macd_divergence',
    'get_macd_signal',
    'detect_zero_line_cross',
    # Stochastic
    'calculate_stochastic',
    'detect_stochastic_signals',
    'get_stochastic_interpretation',
    'detect_stochastic_divergence',
    # Moving Averages
    'calculate_sma',
    'calculate_ema',
    'calculate_wma',
    'calculate_multiple_smas',
    'calculate_multiple_emas',
    'detect_ma_crossover',
    'detect_golden_death_cross',
    'get_ma_trend',
    'calculate_ma_ribbon',
    'detect_ma_support_resistance',
]
