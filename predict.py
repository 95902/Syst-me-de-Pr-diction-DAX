"""Script to make predictions using trained model."""

import argparse
from pathlib import Path
from datetime import datetime
from src.data.fetcher import DataFetcher
from src.data.features import calculate_all_indicators
from src.data.preprocessor import DataPreprocessor
from src.models.lstm_model import LSTMModel
from src.models.predictor import Predictor
from src.utils.logger import log


def make_prediction(
    model_path: str = "data/models/best_model.keras",
    scaler_path: str = "data/models/scaler.pkl",
    days_ahead: int = 1,
    symbol: str = "^GDAXI"
):
    """
    Make price predictions using trained model.

    Args:
        model_path: Path to trained model
        scaler_path: Path to fitted scaler
        days_ahead: Number of days to predict (1, 7, or 30)
        symbol: Stock symbol
    """
    log.info("=" * 50)
    log.info("DAX Price Prediction")
    log.info("=" * 50)

    # 1. Load model
    if not Path(model_path).exists():
        log.error(f"Model not found at {model_path}")
        log.error("Please train a model first using train_model.py")
        return

    log.info(f"Loading model from {model_path}...")
    model = LSTMModel()
    model.load_model(model_path)

    # 2. Load preprocessor
    if not Path(scaler_path).exists():
        log.error(f"Scaler not found at {scaler_path}")
        return

    log.info(f"Loading preprocessor from {scaler_path}...")
    preprocessor = DataPreprocessor()
    preprocessor.load_scaler(scaler_path)

    # 3. Fetch recent data
    log.info(f"Fetching recent data for {symbol}...")
    fetcher = DataFetcher(symbol=symbol)
    df = fetcher.fetch_data(start_date="2023-01-01")  # Last ~2 years

    # 4. Calculate indicators
    log.info("Calculating indicators...")
    df_with_indicators = calculate_all_indicators(df)

    # 5. Make predictions
    log.info(f"Generating {days_ahead}-day prediction...")
    predictor = Predictor(model, preprocessor)

    if days_ahead == 1:
        # Single day prediction
        result = predictor.predict_next_day(df_with_indicators)

        log.info("=" * 50)
        log.info("NEXT DAY PREDICTION")
        log.info("=" * 50)
        log.info(f"Current Price:     €{result['current_price']:,.2f}")
        log.info(f"Predicted Price:   €{result['prediction']:,.2f}")
        log.info(f"Expected Change:   {result['change_percent']:+.2f}%")
        log.info(f"Direction:         {result['direction'].upper()}")
        log.info(f"Confidence:        {result['confidence']:.1f}%")
        log.info("=" * 50)

        # Generate trading signal
        signal = predictor.generate_trading_signal(df_with_indicators, result)

        log.info("")
        log.info("TRADING SIGNAL")
        log.info("=" * 50)
        log.info(f"Signal:            {signal['signal']}")
        log.info(f"Strength:          {signal['strength']:.1f}%")
        log.info(f"Risk Level:        {signal['risk_level'].upper()}")
        log.info(f"Recommendation:    {signal['recommendation']}")
        log.info("=" * 50)
        log.info("Reasons:")
        for reason in signal['reasons']:
            log.info(f"  - {reason}")
        log.info("=" * 50)

    else:
        # Multi-day prediction
        predictions_df = predictor.predict_multiple_days(
            df_with_indicators,
            days=days_ahead
        )

        log.info("=" * 50)
        log.info(f"{days_ahead}-DAY FORECAST")
        log.info("=" * 50)
        log.info(f"Current Price: €{df_with_indicators['Close'].iloc[-1]:,.2f}")
        log.info("")

        print(predictions_df.to_string(index=False))

        log.info("")
        log.info(f"Average Predicted Price: €{predictions_df['predicted_price'].mean():,.2f}")
        log.info(f"Price Range: €{predictions_df['predicted_price'].min():,.2f} - €{predictions_df['predicted_price'].max():,.2f}")
        log.info("=" * 50)


def main():
    """Main function for CLI."""
    parser = argparse.ArgumentParser(description="Make predictions with trained model")

    parser.add_argument(
        "--model-path",
        type=str,
        default="data/models/best_model.keras",
        help="Path to trained model"
    )
    parser.add_argument(
        "--scaler-path",
        type=str,
        default="data/models/scaler.pkl",
        help="Path to fitted scaler"
    )
    parser.add_argument(
        "--days",
        type=int,
        default=1,
        choices=[1, 7, 30],
        help="Number of days to predict (default: 1)"
    )
    parser.add_argument(
        "--symbol",
        type=str,
        default="^GDAXI",
        help="Stock symbol (default: ^GDAXI)"
    )

    args = parser.parse_args()

    make_prediction(
        model_path=args.model_path,
        scaler_path=args.scaler_path,
        days_ahead=args.days,
        symbol=args.symbol
    )


if __name__ == "__main__":
    main()
