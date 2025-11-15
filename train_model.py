"""Script to train the DAX prediction model."""

import argparse
from pathlib import Path
from src.data.fetcher import DataFetcher
from src.data.features import calculate_all_indicators
from src.data.preprocessor import DataPreprocessor
from src.models.lstm_model import LSTMModel
from src.utils.logger import log
from src.utils.config import config


def train_model(
    symbol: str = "^GDAXI",
    start_date: str = "2015-01-01",
    sequence_length: int = 60,
    epochs: int = 100,
    batch_size: int = 32,
    save_path: str = "data/models/best_model.keras"
):
    """
    Train LSTM model for DAX prediction.

    Args:
        symbol: Stock symbol to train on
        start_date: Start date for historical data
        sequence_length: Number of time steps for LSTM
        epochs: Number of training epochs
        batch_size: Training batch size
        save_path: Path to save trained model
    """
    log.info("=" * 50)
    log.info("Starting DAX Prediction Model Training")
    log.info("=" * 50)

    # 1. Fetch data
    log.info(f"Fetching data for {symbol} from {start_date}...")
    fetcher = DataFetcher(symbol=symbol)
    df = fetcher.fetch_data(start_date=start_date)
    log.info(f"Loaded {len(df)} rows of data")

    # 2. Calculate indicators
    log.info("Calculating technical indicators...")
    df_with_indicators = calculate_all_indicators(df)
    log.info(f"Added indicators, total columns: {len(df_with_indicators.columns)}")

    # 3. Preprocess data
    log.info("Preprocessing data for LSTM...")
    preprocessor = DataPreprocessor(sequence_length=sequence_length)

    # Select features (use numeric columns)
    feature_cols = [col for col in df_with_indicators.columns
                    if df_with_indicators[col].dtype in ['float64', 'int64']]

    log.info(f"Using {len(feature_cols)} features")

    X_train, y_train, X_val, y_val, X_test, y_test = preprocessor.fit_transform(
        df_with_indicators,
        feature_columns=feature_cols
    )

    log.info(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")

    # Save preprocessor
    scaler_path = Path(save_path).parent / "scaler.pkl"
    preprocessor.save_scaler(str(scaler_path))
    log.info(f"Saved preprocessor to {scaler_path}")

    # 4. Build model
    log.info("Building LSTM model...")
    model = LSTMModel()
    model.build_model(input_shape=(sequence_length, len(feature_cols)))

    log.info("Model architecture:")
    print(model.get_summary())

    # 5. Train model
    log.info(f"Starting training for {epochs} epochs...")
    history = model.train(
        X_train, y_train,
        X_val, y_val,
        epochs=epochs,
        batch_size=batch_size,
        checkpoint_path=save_path,
        verbose=1
    )

    log.info("Training completed!")

    # 6. Evaluate on test set
    log.info("Evaluating on test set...")
    metrics = model.evaluate(X_test, y_test)

    log.info("=" * 50)
    log.info("Test Set Results:")
    log.info(f"  RMSE: {metrics['rmse']:.4f}")
    log.info(f"  MAE: {metrics['mae']:.4f}")
    log.info(f"  MAPE: {metrics['mape']:.2f}%")
    log.info(f"  R² Score: {metrics.get('r2', 0):.4f}")
    log.info(f"  Directional Accuracy: {metrics['directional_accuracy']:.1f}%")
    log.info("=" * 50)

    # 7. Save training plot
    plot_path = Path(save_path).parent / "training_history.png"
    model.plot_training_history(save_path=str(plot_path))
    log.info(f"Saved training history plot to {plot_path}")

    log.info(f"Model saved to {save_path}")
    log.info("Training pipeline completed successfully!")

    return model, preprocessor, metrics


def main():
    """Main function for CLI."""
    parser = argparse.ArgumentParser(description="Train DAX prediction model")

    parser.add_argument(
        "--symbol",
        type=str,
        default="^GDAXI",
        help="Stock symbol (default: ^GDAXI)"
    )
    parser.add_argument(
        "--start-date",
        type=str,
        default="2015-01-01",
        help="Start date for training data (default: 2015-01-01)"
    )
    parser.add_argument(
        "--sequence-length",
        type=int,
        default=60,
        help="LSTM sequence length (default: 60)"
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=100,
        help="Number of training epochs (default: 100)"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Training batch size (default: 32)"
    )
    parser.add_argument(
        "--save-path",
        type=str,
        default="data/models/best_model.keras",
        help="Path to save trained model"
    )

    args = parser.parse_args()

    # Train model
    train_model(
        symbol=args.symbol,
        start_date=args.start_date,
        sequence_length=args.sequence_length,
        epochs=args.epochs,
        batch_size=args.batch_size,
        save_path=args.save_path
    )


if __name__ == "__main__":
    main()
