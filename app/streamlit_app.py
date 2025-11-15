"""Main Streamlit application for DAX Price Predictor."""

import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.fetcher import DataFetcher
from src.data.features import calculate_all_indicators
from src.data.preprocessor import DataPreprocessor
from src.models.lstm_model import LSTMModel
from src.models.predictor import Predictor, Backtester
from src.visualization.charts import (
    create_candlestick_chart,
    create_rsi_chart,
    create_macd_chart,
    create_stochastic_chart,
    create_predictions_chart,
    create_technical_analysis_dashboard,
    create_training_history_chart
)
from src.utils.config import config
from src.utils.logger import log

# Page configuration
st.set_page_config(
    page_title="DAX Price Predictor",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .stMetric {
        background-color: #f0f2f6;
        padding: 15px;
        border-radius: 10px;
    }
    .big-font {
        font-size:20px !important;
        font-weight: bold;
    }
    </style>
    """, unsafe_allow_html=True)


# Cache data loading
@st.cache_data(ttl=3600)
def load_data(days_back=365):
    """Load and cache DAX data."""
    try:
        fetcher = DataFetcher()
        start_date = (datetime.now() - timedelta(days=days_back)).strftime("%Y-%m-%d")
        df = fetcher.fetch_data(start_date=start_date)

        # Calculate indicators
        df_with_indicators = calculate_all_indicators(df)

        return df_with_indicators
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return None


@st.cache_resource
def load_model():
    """Load trained model."""
    try:
        model = LSTMModel()
        model_path = "data/models/best_model.keras"

        if Path(model_path).exists():
            model.load_model(model_path)
            return model
        else:
            st.warning("No trained model found. Please train a model first.")
            return None
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None


@st.cache_resource
def load_preprocessor():
    """Load fitted preprocessor."""
    try:
        preprocessor = DataPreprocessor()
        scaler_path = "data/models/scaler.pkl"

        if Path(scaler_path).exists():
            preprocessor.load_scaler(scaler_path)
            return preprocessor
        else:
            st.warning("No preprocessor found. Please train a model first.")
            return None
    except Exception as e:
        st.error(f"Error loading preprocessor: {e}")
        return None


def render_sidebar():
    """Render sidebar with navigation and settings."""
    with st.sidebar:
        st.title("📈 DAX Predictor")
        st.markdown("---")

        # Navigation
        page = st.radio(
            "Navigation",
            ["📊 Dashboard", "📈 Technical Analysis",
             "🔮 Predictions", "🧠 Model Training", "📄 Reports"],
            label_visibility="collapsed"
        )

        st.markdown("---")

        # Settings
        st.subheader("⚙️ Settings")

        days_back = st.slider("Historical Data (days)", 180, 730, 365)

        st.markdown("---")

        # Info
        st.info("""
        **DAX Predictor**

        Advanced LSTM-based prediction system for DAX index.

        Features:
        - Real-time predictions
        - Technical analysis
        - Trading signals
        - Model training

        Version: 1.0.0
        """)

        return page, days_back


def render_dashboard(df):
    """Render main dashboard page."""
    st.title("📊 DAX Index Dashboard")

    if df is None or len(df) == 0:
        st.error("No data available")
        return

    # Load model and preprocessor
    model = load_model()
    preprocessor = load_preprocessor()

    # KPIs Row
    col1, col2, col3, col4 = st.columns(4)

    current_price = df['Close'].iloc[-1]
    prev_price = df['Close'].iloc[-2]
    daily_change = current_price - prev_price
    daily_change_pct = (daily_change / prev_price) * 100

    with col1:
        st.metric(
            "Current Price",
            f"€{current_price:,.2f}",
            delta=f"{daily_change_pct:+.2f}%"
        )

    with col2:
        if model and preprocessor:
            try:
                predictor = Predictor(model, preprocessor)
                pred = predictor.predict_next_day(df)
                st.metric(
                    "Tomorrow's Prediction",
                    f"€{pred['prediction']:,.2f}",
                    delta=f"{pred['change_percent']:+.2f}%"
                )
            except:
                st.metric("Tomorrow's Prediction", "N/A", delta="Model not ready")
        else:
            st.metric("Tomorrow's Prediction", "N/A", delta="Train model first")

    with col3:
        # Trading signal
        if model and preprocessor:
            try:
                predictor = Predictor(model, preprocessor)
                signal = predictor.generate_trading_signal(df)
                signal_emoji = "🟢" if signal['signal'] == "BUY" else "🔴" if signal['signal'] == "SELL" else "🟡"
                st.metric(
                    "Signal",
                    f"{signal_emoji} {signal['signal']}",
                    delta=f"{signal['strength']:.0f}% strength"
                )
            except:
                st.metric("Signal", "🟡 HOLD", delta="N/A")
        else:
            st.metric("Signal", "🟡 HOLD", delta="N/A")

    with col4:
        # Volume
        current_volume = df['Volume'].iloc[-1]
        avg_volume = df['Volume'].tail(20).mean()
        volume_ratio = (current_volume / avg_volume - 1) * 100
        st.metric(
            "Volume",
            f"{current_volume/1e6:.1f}M",
            delta=f"{volume_ratio:+.1f}% vs avg"
        )

    st.markdown("---")

    # Main chart
    st.subheader("Price Chart with Indicators")
    fig = create_candlestick_chart(df.tail(180), show_volume=True)
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # Two columns: Indicators + Statistics
    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("📊 Current Indicators")

        ind_df = pd.DataFrame({
            'Indicator': ['RSI', 'MACD', 'Stochastic %K', 'SMA 20', 'SMA 50', 'SMA 200'],
            'Value': [
                f"{df['RSI'].iloc[-1]:.2f}",
                f"{df['MACD'].iloc[-1]:.2f}",
                f"{df['Stoch_K'].iloc[-1]:.2f}",
                f"€{df['SMA_20'].iloc[-1]:.2f}" if 'SMA_20' in df.columns else "N/A",
                f"€{df['SMA_50'].iloc[-1]:.2f}" if 'SMA_50' in df.columns else "N/A",
                f"€{df['SMA_200'].iloc[-1]:.2f}" if 'SMA_200' in df.columns else "N/A",
            ],
            'Status': [
                '🔴 Overbought' if df['RSI'].iloc[-1] > 70 else '🟢 Oversold' if df['RSI'].iloc[-1] < 30 else '🟡 Neutral',
                '🟢 Bullish' if df['MACD'].iloc[-1] > df['MACD_Signal'].iloc[-1] else '🔴 Bearish',
                '🔴 Overbought' if df['Stoch_K'].iloc[-1] > 80 else '🟢 Oversold' if df['Stoch_K'].iloc[-1] < 20 else '🟡 Neutral',
                '🟢 Above' if current_price > df['SMA_20'].iloc[-1] else '🔴 Below',
                '🟢 Above' if current_price > df['SMA_50'].iloc[-1] else '🔴 Below',
                '🟢 Above' if current_price > df['SMA_200'].iloc[-1] else '🔴 Below',
            ]
        })

        st.dataframe(ind_df, use_container_width=True, hide_index=True)

    with col2:
        st.subheader("📈 Statistics (30 Days)")

        returns_30d = (df['Close'].iloc[-1] / df['Close'].iloc[-30] - 1) * 100
        volatility = df['Returns'].tail(30).std() * np.sqrt(252) * 100
        high_30d = df['High'].tail(30).max()
        low_30d = df['Low'].tail(30).min()

        stats_df = pd.DataFrame({
            'Metric': ['30-Day Return', 'Annualized Volatility', '30-Day High', '30-Day Low', 'High-Low Range'],
            'Value': [
                f"{returns_30d:+.2f}%",
                f"{volatility:.2f}%",
                f"€{high_30d:,.2f}",
                f"€{low_30d:,.2f}",
                f"€{high_30d - low_30d:,.2f} ({(high_30d/low_30d - 1)*100:.2f}%)"
            ]
        })

        st.dataframe(stats_df, use_container_width=True, hide_index=True)


def render_technical_analysis(df):
    """Render technical analysis page."""
    st.title("📈 Technical Analysis")

    if df is None:
        st.error("No data available")
        return

    # Date range selector
    col1, col2 = st.columns(2)
    with col1:
        days = st.selectbox("Time Period", [30, 90, 180, 365], index=2)

    df_display = df.tail(days)

    # Tabs for different indicators
    tab1, tab2, tab3, tab4, tab5 = st.tabs(["Overview", "RSI", "MACD", "Stochastic", "Moving Averages"])

    with tab1:
        st.subheader("Technical Analysis Overview")
        fig = create_technical_analysis_dashboard(df_display)
        st.plotly_chart(fig, use_container_width=True)

    with tab1:
        st.subheader("Relative Strength Index (RSI)")

        col1, col2 = st.columns([2, 1])

        with col1:
            fig = create_rsi_chart(df_display)
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            current_rsi = df['RSI'].iloc[-1]
            st.metric("Current RSI", f"{current_rsi:.2f}")

            if current_rsi > 70:
                st.error("⚠️ **Overbought Zone**\n\nRSI above 70 suggests the asset may be overvalued.")
            elif current_rsi < 30:
                st.success("✅ **Oversold Zone**\n\nRSI below 30 suggests the asset may be undervalued.")
            else:
                st.info("ℹ️ **Neutral Zone**\n\nRSI between 30-70 indicates normal trading range.")

    with tab2:
        st.subheader("MACD (Moving Average Convergence Divergence)")

        col1, col2 = st.columns([2, 1])

        with col1:
            fig = create_macd_chart(df_display)
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            macd_val = df['MACD'].iloc[-1]
            signal_val = df['MACD_Signal'].iloc[-1]
            hist_val = df['MACD_Hist'].iloc[-1]

            st.metric("MACD", f"{macd_val:.2f}")
            st.metric("Signal", f"{signal_val:.2f}")
            st.metric("Histogram", f"{hist_val:.2f}")

            if macd_val > signal_val:
                st.success("🟢 **Bullish Signal**\n\nMACD above signal line.")
            else:
                st.error("🔴 **Bearish Signal**\n\nMACD below signal line.")

    with tab3:
        st.subheader("Stochastic Oscillator")

        col1, col2 = st.columns([2, 1])

        with col1:
            fig = create_stochastic_chart(df_display)
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            stoch_k = df['Stoch_K'].iloc[-1]
            stoch_d = df['Stoch_D'].iloc[-1]

            st.metric("%K", f"{stoch_k:.2f}")
            st.metric("%D", f"{stoch_d:.2f}")

            if stoch_k > 80:
                st.warning("⚠️ **Overbought**\n\nStochastic above 80.")
            elif stoch_k < 20:
                st.success("✅ **Oversold**\n\nStochastic below 20.")
            else:
                st.info("ℹ️ **Neutral**")

    with tab4:
        st.subheader("Moving Averages")

        fig = create_candlestick_chart(df_display, show_volume=False, show_sma=True)
        st.plotly_chart(fig, use_container_width=True)

        # MA analysis
        st.markdown("### Moving Average Analysis")

        current_price = df['Close'].iloc[-1]
        sma_20 = df['SMA_20'].iloc[-1]
        sma_50 = df['SMA_50'].iloc[-1]
        sma_200 = df['SMA_200'].iloc[-1]

        ma_data = {
            'MA': ['SMA 20', 'SMA 50', 'SMA 200'],
            'Value': [f"€{sma_20:.2f}", f"€{sma_50:.2f}", f"€{sma_200:.2f}"],
            'Distance': [
                f"{((current_price/sma_20 - 1)*100):+.2f}%",
                f"{((current_price/sma_50 - 1)*100):+.2f}%",
                f"{((current_price/sma_200 - 1)*100):+.2f}%"
            ],
            'Status': [
                '🟢 Above' if current_price > sma_20 else '🔴 Below',
                '🟢 Above' if current_price > sma_50 else '🔴 Below',
                '🟢 Above' if current_price > sma_200 else '🔴 Below'
            ]
        }

        st.dataframe(pd.DataFrame(ma_data), use_container_width=True, hide_index=True)


def render_predictions(df):
    """Render predictions page."""
    st.title("🔮 Price Predictions")

    if df is None:
        st.error("No data available")
        return

    model = load_model()
    preprocessor = load_preprocessor()

    if not model or not preprocessor:
        st.warning("Please train a model first in the Model Training page.")
        return

    try:
        predictor = Predictor(model, preprocessor)

        # Prediction horizon selector
        horizon = st.selectbox(
            "Prediction Horizon",
            ["1 Day", "7 Days", "30 Days"]
        )

        days_map = {"1 Day": 1, "7 Days": 7, "30 Days": 30}
        days = days_map[horizon]

        # Generate predictions
        with st.spinner("Generating predictions..."):
            if days == 1:
                pred = predictor.predict_next_day(df)

                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Predicted Price", f"€{pred['prediction']:,.2f}")
                with col2:
                    st.metric("Expected Change", f"{pred['change_percent']:+.2f}%")
                with col3:
                    st.metric("Confidence", f"{pred['confidence']:.1f}%")

                st.markdown("---")
                st.info(f"**Direction:** {pred['direction'].upper()}")

            else:
                predictions_df = predictor.predict_multiple_days(df, days=days)

                # Show predictions chart
                fig = create_predictions_chart(df.tail(90), predictions_df)
                st.plotly_chart(fig, use_container_width=True)

                # Show predictions table
                st.subheader("Detailed Predictions")
                display_df = predictions_df.copy()
                display_df['date'] = pd.to_datetime(display_df['date']).dt.strftime('%Y-%m-%d')
                display_df['predicted_price'] = display_df['predicted_price'].apply(lambda x: f"€{x:,.2f}")
                display_df['lower_bound'] = display_df['lower_bound'].apply(lambda x: f"€{x:,.2f}")
                display_df['upper_bound'] = display_df['upper_bound'].apply(lambda x: f"€{x:,.2f}")

                st.dataframe(display_df, use_container_width=True, hide_index=True)

        st.markdown("---")

        # Model performance
        st.subheader("📊 Model Performance")

        # Note: In real implementation, you'd evaluate on test set
        st.info("""
        **Model Metrics** (on test set):
        - RMSE: To be calculated after training
        - MAE: To be calculated after training
        - MAPE: To be calculated after training
        - Directional Accuracy: To be calculated after training
        """)

    except Exception as e:
        st.error(f"Error generating predictions: {e}")


def render_model_training(df):
    """Render model training page."""
    st.title("🧠 Model Training")

    if df is None:
        st.error("No data available")
        return

    st.warning("⚠️ Model training can take 20-30 minutes depending on your hardware.")

    # Hyperparameters
    st.subheader("Hyperparameters")

    col1, col2 = st.columns(2)

    with col1:
        sequence_length = st.slider("Sequence Length", 30, 90, 60)
        lstm_units_1 = st.slider("LSTM Layer 1 Units", 25, 100, 50)
        lstm_units_2 = st.slider("LSTM Layer 2 Units", 25, 100, 50)
        lstm_units_3 = st.slider("LSTM Layer 3 Units", 25, 100, 50)

    with col2:
        dropout_rate = st.slider("Dropout Rate", 0.1, 0.5, 0.2)
        learning_rate = st.select_slider(
            "Learning Rate",
            options=[0.0001, 0.0005, 0.001, 0.005, 0.01],
            value=0.001
        )
        epochs = st.slider("Epochs", 50, 200, 100)
        batch_size = st.slider("Batch Size", 16, 64, 32)

    # Training button
    if st.button("🚀 Start Training", type="primary"):
        try:
            with st.spinner("Preparing data..."):
                # Prepare data
                preprocessor = DataPreprocessor(sequence_length=sequence_length)

                # Select features (simplified - in production, select carefully)
                feature_cols = [col for col in df.columns if df[col].dtype in ['float64', 'int64']]

                X_train, y_train, X_val, y_val, X_test, y_test = preprocessor.fit_transform(
                    df,
                    feature_columns=feature_cols
                )

                # Save preprocessor
                preprocessor.save_scaler("data/models/scaler.pkl")

                st.success(f"Data prepared: {len(X_train)} train, {len(X_val)} val, {len(X_test)} test samples")

            with st.spinner("Building model..."):
                # Build model
                model_config = {
                    'architecture': {
                        'lstm_layers': [lstm_units_1, lstm_units_2, lstm_units_3],
                        'dropout_rate': dropout_rate,
                        'dense_units': 25
                    },
                    'training': {
                        'learning_rate': learning_rate,
                        'batch_size': batch_size,
                        'epochs': epochs
                    },
                    'callbacks': config.get('model.callbacks', {})
                }

                model = LSTMModel(model_config)
                model.build_model(input_shape=(sequence_length, len(feature_cols)))

                st.success("Model built successfully!")

            # Training progress
            progress_bar = st.progress(0)
            status_text = st.empty()

            # Train model
            status_text.text("Training in progress...")

            history = model.train(
                X_train, y_train,
                X_val, y_val,
                epochs=epochs,
                batch_size=batch_size,
                verbose=0
            )

            progress_bar.progress(100)
            status_text.text("Training completed!")

            st.success("✅ Training completed successfully!")
            st.balloons()

            # Show training history
            st.subheader("Training History")
            fig = create_training_history_chart(history.history)
            st.plotly_chart(fig, use_container_width=True)

            # Evaluate on test set
            st.subheader("Test Set Evaluation")
            metrics = model.evaluate(X_test, y_test)

            col1, col2, col3, col4 = st.columns(4)
            col1.metric("RMSE", f"{metrics['rmse']:.4f}")
            col2.metric("MAE", f"{metrics['mae']:.4f}")
            col3.metric("MAPE", f"{metrics['mape']:.2f}%")
            col4.metric("Direction Acc", f"{metrics['directional_accuracy']:.1f}%")

        except Exception as e:
            st.error(f"Error during training: {e}")
            import traceback
            st.code(traceback.format_exc())

    else:
        st.info("Configure hyperparameters above and click 'Start Training' to begin.")


def render_reports(df):
    """Render reports page."""
    st.title("📄 Reports & Export")

    if df is None:
        st.error("No data available")
        return

    st.subheader("Export Data")

    col1, col2 = st.columns(2)

    with col1:
        # Export historical data
        csv = df.to_csv()
        st.download_button(
            label="📥 Download Historical Data (CSV)",
            data=csv,
            file_name=f"dax_data_{datetime.now().strftime('%Y%m%d')}.csv",
            mime="text/csv"
        )

    with col2:
        # Export indicators
        if 'RSI' in df.columns:
            indicators_df = df[['Close', 'RSI', 'MACD', 'MACD_Signal', 'Stoch_K', 'Stoch_D']]
            csv_ind = indicators_df.to_csv()
            st.download_button(
                label="📥 Download Indicators (CSV)",
                data=csv_ind,
                file_name=f"dax_indicators_{datetime.now().strftime('%Y%m%d')}.csv",
                mime="text/csv"
            )

    st.markdown("---")

    # Summary report
    st.subheader("Summary Report")

    current_price = df['Close'].iloc[-1]
    returns_1d = (df['Close'].iloc[-1] / df['Close'].iloc[-2] - 1) * 100
    returns_7d = (df['Close'].iloc[-1] / df['Close'].iloc[-7] - 1) * 100
    returns_30d = (df['Close'].iloc[-1] / df['Close'].iloc[-30] - 1) * 100

    report_text = f"""
    **DAX Price Predictor - Summary Report**
    Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

    **Current Market Status:**
    - Current Price: €{current_price:,.2f}
    - 1-Day Return: {returns_1d:+.2f}%
    - 7-Day Return: {returns_7d:+.2f}%
    - 30-Day Return: {returns_30d:+.2f}%

    **Technical Indicators:**
    - RSI: {df['RSI'].iloc[-1]:.2f}
    - MACD: {df['MACD'].iloc[-1]:.2f}
    - Stochastic %K: {df['Stoch_K'].iloc[-1]:.2f}

    **Moving Averages:**
    - SMA 20: €{df['SMA_20'].iloc[-1]:,.2f}
    - SMA 50: €{df['SMA_50'].iloc[-1]:,.2f}
    - SMA 200: €{df['SMA_200'].iloc[-1]:,.2f}
    """

    st.text_area("Report Preview", report_text, height=300)

    st.download_button(
        label="📥 Download Report (TXT)",
        data=report_text,
        file_name=f"dax_report_{datetime.now().strftime('%Y%m%d')}.txt",
        mime="text/plain"
    )


def main():
    """Main application function."""
    # Render sidebar and get navigation choice
    page, days_back = render_sidebar()

    # Load data
    df = load_data(days_back)

    # Render selected page
    if page == "📊 Dashboard":
        render_dashboard(df)
    elif page == "📈 Technical Analysis":
        render_technical_analysis(df)
    elif page == "🔮 Predictions":
        render_predictions(df)
    elif page == "🧠 Model Training":
        render_model_training(df)
    elif page == "📄 Reports":
        render_reports(df)


if __name__ == "__main__":
    main()
