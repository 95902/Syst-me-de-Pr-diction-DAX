"""Prediction module for generating forecasts and trading signals."""

import numpy as np
import pandas as pd
from typing import Dict, Tuple, Optional, List
from datetime import datetime, timedelta
from src.models.lstm_model import LSTMModel
from src.data.preprocessor import DataPreprocessor
from src.utils.logger import log
from src.utils.metrics import calculate_confidence_interval
from src.utils.config import config


class Predictor:
    """Generate predictions and trading signals from trained LSTM model."""

    def __init__(
        self,
        model: LSTMModel,
        preprocessor: DataPreprocessor
    ):
        """
        Initialize predictor with trained model and preprocessor.

        Args:
            model: Trained LSTM model
            preprocessor: Fitted data preprocessor
        """
        self.model = model
        self.preprocessor = preprocessor

        if self.model.model is None:
            raise ValueError("Model must be built and trained")

        if not self.preprocessor.is_fitted:
            raise ValueError("Preprocessor must be fitted")

        log.info("Predictor initialized")

    def predict_next_day(
        self,
        historical_data: pd.DataFrame
    ) -> Dict[str, float]:
        """
        Predict next day's close price.

        Args:
            historical_data: DataFrame with recent historical data (with features)

        Returns:
            Dictionary with:
            - prediction: Predicted close price
            - current_price: Current close price
            - change: Absolute change
            - change_percent: Percentage change
            - confidence: Prediction confidence (0-100)
            - direction: 'up' or 'down'
        """
        log.info("Predicting next day's price...")

        # Get current price
        current_price = historical_data['Close'].iloc[-1]

        # Prepare data for prediction
        X = self.preprocessor.transform(historical_data, create_sequences=True)

        if len(X) == 0:
            raise ValueError("Not enough historical data for prediction")

        # Get last sequence
        X_latest = X[-1:] # Shape: (1, seq_length, n_features)

        # Make prediction with uncertainty
        pred_normalized, std_normalized = self.model.predict_with_uncertainty(
            X_latest,
            n_simulations=config.get('prediction.n_simulations', 100)
        )

        # Inverse transform to original scale
        prediction = self.preprocessor.inverse_transform_predictions(
            np.array([pred_normalized[0]])
        )[0]

        # Calculate uncertainty in original scale
        std_original = std_normalized[0] * (
            self.preprocessor.scaler.data_max_[
                self.preprocessor.feature_columns.index(self.preprocessor.target_column)
            ] - self.preprocessor.scaler.data_min_[
                self.preprocessor.feature_columns.index(self.preprocessor.target_column)
            ]
        )

        # Calculate changes
        change = prediction - current_price
        change_percent = (change / current_price) * 100

        # Calculate confidence (inverse of uncertainty)
        confidence = max(0, min(100, 100 * (1 - std_normalized[0])))

        # Determine direction
        direction = 'up' if change > 0 else 'down'

        result = {
            'prediction': float(prediction),
            'current_price': float(current_price),
            'change': float(change),
            'change_percent': float(change_percent),
            'confidence': float(confidence),
            'direction': direction,
            'uncertainty': float(std_original)
        }

        log.info(f"Next day prediction: {prediction:.2f} ({change_percent:+.2f}%)")

        return result

    def predict_multiple_days(
        self,
        historical_data: pd.DataFrame,
        days: int = 7
    ) -> pd.DataFrame:
        """
        Predict multiple days ahead using recursive forecasting.

        Process:
        1. Predict day 1
        2. Add prediction to historical data
        3. Predict day 2
        4. Repeat...

        Args:
            historical_data: DataFrame with historical data
            days: Number of days to predict

        Returns:
            DataFrame with columns:
            - date: Prediction date
            - predicted_price: Predicted close price
            - lower_bound: Confidence interval lower bound
            - upper_bound: Confidence interval upper bound
        """
        log.info(f"Predicting {days} days ahead...")

        # Prepare for recursive prediction
        df_temp = historical_data.copy()

        predictions = []
        dates = []
        lower_bounds = []
        upper_bounds = []

        # Get last date
        last_date = df_temp.index[-1]

        for day in range(1, days + 1):
            # Predict next day
            pred_result = self.predict_next_day(df_temp)

            # Store prediction
            predicted_price = pred_result['prediction']
            uncertainty = pred_result.get('uncertainty', 0)

            predictions.append(predicted_price)

            # Calculate next date
            next_date = last_date + timedelta(days=day)
            dates.append(next_date)

            # Calculate confidence intervals (95%)
            confidence_level = config.get('prediction.confidence_level', 0.95)
            z_score = 1.96  # For 95% confidence
            lower_bound = predicted_price - z_score * uncertainty
            upper_bound = predicted_price + z_score * uncertainty

            lower_bounds.append(lower_bound)
            upper_bounds.append(upper_bound)

            # Create new row with prediction
            # Note: This is a simplified approach - ideally we'd predict all features
            new_row = df_temp.iloc[-1:].copy()
            new_row.index = [next_date]
            new_row['Close'] = predicted_price
            new_row['Open'] = predicted_price
            new_row['High'] = predicted_price * 1.01  # Rough estimate
            new_row['Low'] = predicted_price * 0.99   # Rough estimate

            # Append to temporary dataframe
            df_temp = pd.concat([df_temp, new_row])

            # Recalculate features for new row
            # (This is a simplification - in production, use proper feature engineering)

        # Create result DataFrame
        result_df = pd.DataFrame({
            'date': dates,
            'predicted_price': predictions,
            'lower_bound': lower_bounds,
            'upper_bound': upper_bounds
        })
        result_df['confidence_width'] = result_df['upper_bound'] - result_df['lower_bound']

        log.info(f"Generated {len(result_df)} day predictions")

        return result_df

    def generate_trading_signal(
        self,
        historical_data: pd.DataFrame,
        predictions: Optional[Dict] = None
    ) -> Dict[str, any]:
        """
        Generate trading signals based on predictions and indicators.

        Signal Logic:
        - BUY: Predicted change > threshold AND RSI < 40 AND MACD bullish
        - SELL: Predicted change < -threshold AND RSI > 60 AND MACD bearish
        - HOLD: Otherwise

        Args:
            historical_data: DataFrame with indicators
            predictions: Optional prediction dict (if None, generates new)

        Returns:
            Dictionary with:
            - signal: 'BUY', 'SELL', or 'HOLD'
            - strength: Signal strength (0-100)
            - reasons: List of supporting reasons
            - risk_level: 'low', 'medium', or 'high'
            - recommendation: Text recommendation
        """
        log.info("Generating trading signal...")

        # Get prediction if not provided
        if predictions is None:
            predictions = self.predict_next_day(historical_data)

        # Get thresholds from config
        buy_threshold = config.get('trading.signal_thresholds.buy.min_predicted_change', 0.5)
        sell_threshold = config.get('trading.signal_thresholds.sell.min_predicted_change', -0.5)
        buy_rsi_max = config.get('trading.signal_thresholds.buy.max_rsi', 40)
        sell_rsi_min = config.get('trading.signal_thresholds.sell.min_rsi', 60)

        # Get current indicators
        rsi = historical_data['RSI'].iloc[-1] if 'RSI' in historical_data.columns else 50
        macd = historical_data['MACD'].iloc[-1] if 'MACD' in historical_data.columns else 0
        macd_signal = historical_data['MACD_Signal'].iloc[-1] if 'MACD_Signal' in historical_data.columns else 0
        stoch_k = historical_data['Stoch_K'].iloc[-1] if 'Stoch_K' in historical_data.columns else 50

        # Initialize
        signal = 'HOLD'
        reasons = []
        strength_scores = []

        predicted_change = predictions['change_percent']
        confidence = predictions['confidence']

        # BUY signal conditions
        if predicted_change > buy_threshold:
            reasons.append(f"Predicted price increase of {predicted_change:.2f}%")
            strength_scores.append(min(100, abs(predicted_change) * 10))

            if rsi < buy_rsi_max:
                reasons.append(f"RSI oversold ({rsi:.1f})")
                strength_scores.append((buy_rsi_max - rsi) / buy_rsi_max * 100)

            if macd > macd_signal:
                reasons.append("MACD bullish crossover")
                strength_scores.append(50)

            if stoch_k < 20:
                reasons.append(f"Stochastic oversold ({stoch_k:.1f})")
                strength_scores.append(30)

            if len(reasons) >= 2:
                signal = 'BUY'

        # SELL signal conditions
        elif predicted_change < sell_threshold:
            reasons.append(f"Predicted price decrease of {predicted_change:.2f}%")
            strength_scores.append(min(100, abs(predicted_change) * 10))

            if rsi > sell_rsi_min:
                reasons.append(f"RSI overbought ({rsi:.1f})")
                strength_scores.append((rsi - sell_rsi_min) / (100 - sell_rsi_min) * 100)

            if macd < macd_signal:
                reasons.append("MACD bearish crossover")
                strength_scores.append(50)

            if stoch_k > 80:
                reasons.append(f"Stochastic overbought ({stoch_k:.1f})")
                strength_scores.append(30)

            if len(reasons) >= 2:
                signal = 'SELL'

        # HOLD if no strong signal
        if signal == 'HOLD':
            reasons = [
                "No strong signal detected",
                f"Predicted change: {predicted_change:+.2f}%",
                f"RSI neutral: {rsi:.1f}"
            ]
            strength_scores = [20]

        # Calculate overall strength
        strength = np.mean(strength_scores) if strength_scores else 0
        strength = min(100, max(0, strength))

        # Adjust strength by confidence
        strength = strength * (confidence / 100)

        # Determine risk level
        if confidence > 70 and strength > 60:
            risk_level = 'low'
        elif confidence > 50 and strength > 40:
            risk_level = 'medium'
        else:
            risk_level = 'high'

        # Generate recommendation
        if signal == 'BUY':
            recommendation = f"Consider buying. {len(reasons)} bullish indicators detected."
        elif signal == 'SELL':
            recommendation = f"Consider selling. {len(reasons)} bearish indicators detected."
        else:
            recommendation = "Hold position. Wait for clearer signals."

        result = {
            'signal': signal,
            'strength': float(strength),
            'reasons': reasons,
            'risk_level': risk_level,
            'recommendation': recommendation,
            'confidence': float(confidence),
            'predicted_change': float(predicted_change)
        }

        log.info(f"Generated signal: {signal} (strength: {strength:.1f}%)")

        return result

    def evaluate_prediction_quality(
        self,
        predictions_df: pd.DataFrame,
        actuals_df: pd.DataFrame
    ) -> Dict[str, float]:
        """
        Evaluate prediction quality by comparing with actual values.

        Args:
            predictions_df: DataFrame with predictions
            actuals_df: DataFrame with actual values

        Returns:
            Dictionary with quality metrics
        """
        # Align dataframes by date
        merged = predictions_df.merge(
            actuals_df[['Close']],
            left_on='date',
            right_index=True,
            how='inner'
        )

        if len(merged) == 0:
            log.warning("No overlapping dates for evaluation")
            return {}

        predictions = merged['predicted_price'].values
        actuals = merged['Close'].values

        # Calculate metrics
        from src.utils.metrics import calculate_all_metrics

        metrics = calculate_all_metrics(actuals, predictions)

        # Calculate coverage (% of actuals within confidence intervals)
        if 'lower_bound' in merged.columns and 'upper_bound' in merged.columns:
            within_ci = (
                (actuals >= merged['lower_bound'].values) &
                (actuals <= merged['upper_bound'].values)
            )
            coverage = within_ci.mean() * 100
            metrics['ci_coverage'] = coverage

        log.info(f"Prediction quality: MAPE={metrics.get('mape', 0):.2f}%")

        return metrics


class Backtester:
    """Backtest trading strategies based on predictions."""

    def __init__(self, initial_capital: float = 10000):
        """
        Initialize backtester.

        Args:
            initial_capital: Starting capital
        """
        self.initial_capital = initial_capital
        log.info(f"Backtester initialized with capital: €{initial_capital:,.2f}")

    def run_backtest(
        self,
        historical_data: pd.DataFrame,
        signals: pd.DataFrame,
        commission: float = 0.001  # 0.1%
    ) -> Dict[str, any]:
        """
        Run backtest simulation.

        Args:
            historical_data: DataFrame with price data
            signals: DataFrame with trading signals
            commission: Commission rate per trade

        Returns:
            Dictionary with backtest results
        """
        log.info("Running backtest...")

        capital = self.initial_capital
        position = 0  # Number of shares
        trades = []

        # Align signals with price data
        for idx, signal_row in signals.iterrows():
            if idx not in historical_data.index:
                continue

            price = historical_data.loc[idx, 'Close']
            signal = signal_row.get('signal', 'HOLD')

            if signal == 'BUY' and position == 0:
                # Buy
                shares = int(capital / price)
                cost = shares * price * (1 + commission)

                if cost <= capital:
                    position = shares
                    capital -= cost

                    trades.append({
                        'date': idx,
                        'type': 'BUY',
                        'price': price,
                        'shares': shares,
                        'capital': capital
                    })

            elif signal == 'SELL' and position > 0:
                # Sell
                proceeds = position * price * (1 - commission)
                capital += proceeds

                trades.append({
                    'date': idx,
                    'type': 'SELL',
                    'price': price,
                    'shares': position,
                    'capital': capital
                })

                position = 0

        # Close final position
        if position > 0:
            final_price = historical_data['Close'].iloc[-1]
            proceeds = position * final_price * (1 - commission)
            capital += proceeds

        # Calculate metrics
        total_return = (capital - self.initial_capital) / self.initial_capital * 100
        n_trades = len(trades)
        winning_trades = sum(1 for i in range(1, len(trades), 2) if i < len(trades) and trades[i]['capital'] > trades[i-1]['capital'])
        win_rate = (winning_trades / (n_trades // 2)) * 100 if n_trades > 0 else 0

        result = {
            'final_capital': float(capital),
            'total_return': float(total_return),
            'n_trades': n_trades,
            'win_rate': float(win_rate),
            'trades': trades
        }

        log.info(f"Backtest complete: Return={total_return:.2f}%, Trades={n_trades}")

        return result
