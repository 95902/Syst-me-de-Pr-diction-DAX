"""Performance metrics for model evaluation."""

import numpy as np
import pandas as pd
from typing import Dict, Tuple, Optional
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


def calculate_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Calculate Root Mean Squared Error.

    Args:
        y_true: True values
        y_pred: Predicted values

    Returns:
        RMSE value
    """
    return np.sqrt(mean_squared_error(y_true, y_pred))


def calculate_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Calculate Mean Absolute Error.

    Args:
        y_true: True values
        y_pred: Predicted values

    Returns:
        MAE value
    """
    return mean_absolute_error(y_true, y_pred)


def calculate_mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Calculate Mean Absolute Percentage Error.

    Args:
        y_true: True values
        y_pred: Predicted values

    Returns:
        MAPE value (in percentage)
    """
    # Avoid division by zero
    mask = y_true != 0
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100


def calculate_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Calculate R² (coefficient of determination).

    Args:
        y_true: True values
        y_pred: Predicted values

    Returns:
        R² score
    """
    return r2_score(y_true, y_pred)


def calculate_directional_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Calculate directional accuracy (percentage of correct direction predictions).

    Args:
        y_true: True values
        y_pred: Predicted values

    Returns:
        Directional accuracy (0-100%)
    """
    if len(y_true) < 2:
        return 0.0

    # Calculate direction of change
    true_direction = np.sign(np.diff(y_true))
    pred_direction = np.sign(np.diff(y_pred))

    # Calculate accuracy
    correct = np.sum(true_direction == pred_direction)
    total = len(true_direction)

    return (correct / total) * 100 if total > 0 else 0.0


def calculate_all_metrics(
    y_true: np.ndarray, y_pred: np.ndarray
) -> Dict[str, float]:
    """
    Calculate all regression metrics.

    Args:
        y_true: True values
        y_pred: Predicted values

    Returns:
        Dictionary with all metrics
    """
    return {
        "rmse": calculate_rmse(y_true, y_pred),
        "mae": calculate_mae(y_true, y_pred),
        "mape": calculate_mape(y_true, y_pred),
        "r2": calculate_r2(y_true, y_pred),
        "directional_accuracy": calculate_directional_accuracy(y_true, y_pred),
    }


def calculate_trading_metrics(
    returns: pd.Series,
    benchmark_returns: Optional[pd.Series] = None,
    risk_free_rate: float = 0.02,
) -> Dict[str, float]:
    """
    Calculate trading performance metrics.

    Args:
        returns: Portfolio returns series
        benchmark_returns: Optional benchmark returns for comparison
        risk_free_rate: Annual risk-free rate (default 2%)

    Returns:
        Dictionary with trading metrics
    """
    # Annualization factor (assuming daily returns)
    ann_factor = 252

    # Total return
    total_return = (1 + returns).prod() - 1

    # Annualized return
    n_periods = len(returns)
    annualized_return = (1 + total_return) ** (ann_factor / n_periods) - 1

    # Volatility (annualized)
    volatility = returns.std() * np.sqrt(ann_factor)

    # Sharpe ratio
    excess_return = annualized_return - risk_free_rate
    sharpe_ratio = excess_return / volatility if volatility > 0 else 0.0

    # Maximum drawdown
    cumulative = (1 + returns).cumprod()
    running_max = cumulative.expanding().max()
    drawdown = (cumulative - running_max) / running_max
    max_drawdown = drawdown.min()

    # Win rate
    win_rate = (returns > 0).sum() / len(returns) * 100

    metrics = {
        "total_return": total_return * 100,
        "annualized_return": annualized_return * 100,
        "volatility": volatility * 100,
        "sharpe_ratio": sharpe_ratio,
        "max_drawdown": max_drawdown * 100,
        "win_rate": win_rate,
    }

    # Add benchmark comparison if provided
    if benchmark_returns is not None:
        benchmark_total = (1 + benchmark_returns).prod() - 1
        metrics["alpha"] = (total_return - benchmark_total) * 100

    return metrics


def calculate_confidence_interval(
    predictions: np.ndarray, confidence: float = 0.95
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Calculate confidence intervals for predictions.

    Args:
        predictions: Array of predictions (shape: n_simulations x n_samples)
        confidence: Confidence level (default 0.95 for 95% CI)

    Returns:
        Tuple of (lower_bounds, upper_bounds)
    """
    lower_percentile = (1 - confidence) / 2 * 100
    upper_percentile = (1 + confidence) / 2 * 100

    lower_bounds = np.percentile(predictions, lower_percentile, axis=0)
    upper_bounds = np.percentile(predictions, upper_percentile, axis=0)

    return lower_bounds, upper_bounds
