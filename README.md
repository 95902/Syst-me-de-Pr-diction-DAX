# 📈 DAX Price Predictor

**Professional LSTM-based prediction system for the German DAX stock index**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.13+-orange.svg)](https://tensorflow.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red.svg)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## 🎯 Overview

DAX Price Predictor is a production-ready machine learning system that uses **Long Short-Term Memory (LSTM)** neural networks to forecast DAX index prices. The system combines deep learning with traditional technical analysis to provide:

- **Next-day price predictions** with confidence intervals
- **Multi-day forecasts** (7, 30 days ahead)
- **Trading signals** (BUY/SELL/HOLD) based on predictions and technical indicators
- **Interactive dashboard** for visualization and analysis
- **Model training interface** with customizable hyperparameters

### Key Features

✅ **Deep Learning**: LSTM architecture optimized for time series prediction
✅ **Technical Indicators**: RSI, MACD, Stochastic, Moving Averages
✅ **Real-time Data**: Automatic fetching from Yahoo Finance
✅ **Interactive UI**: Beautiful Streamlit dashboard
✅ **Production-Ready**: Comprehensive tests, logging, error handling
✅ **Modular Architecture**: Clean, maintainable code structure

---

## 📂 Project Structure

```
dax-predictor/
├── src/                          # Source code
│   ├── data/                     # Data handling
│   │   ├── fetcher.py           # Yahoo Finance data fetcher
│   │   ├── preprocessor.py      # Data preprocessing for LSTM
│   │   └── features.py          # Feature engineering
│   ├── models/                   # Machine learning models
│   │   ├── lstm_model.py        # LSTM architecture
│   │   └── predictor.py         # Prediction & trading signals
│   ├── indicators/               # Technical indicators
│   │   ├── rsi.py               # Relative Strength Index
│   │   ├── macd.py              # MACD indicator
│   │   ├── stochastic.py        # Stochastic Oscillator
│   │   └── moving_averages.py   # SMA, EMA
│   ├── visualization/            # Charts and plots
│   │   └── charts.py            # Plotly interactive charts
│   └── utils/                    # Utilities
│       ├── logger.py            # Logging configuration
│       ├── config.py            # Configuration management
│       └── metrics.py           # Performance metrics
├── app/                          # Streamlit application
│   └── streamlit_app.py         # Main UI application
├── tests/                        # Test suite
│   ├── test_indicators.py       # Indicator tests
│   └── test_preprocessor.py     # Preprocessing tests
├── config/                       # Configuration files
│   └── config.yaml              # Main configuration
├── data/                         # Data storage
│   ├── raw/                     # Raw downloaded data
│   ├── processed/               # Processed data
│   └── models/                  # Saved models
├── logs/                         # Application logs
├── requirements.txt              # Python dependencies
├── setup.py                      # Package setup
└── README.md                     # This file
```

---

## 🚀 Quick Start

### Prerequisites

- Python 3.10 or higher
- pip (Python package manager)
- 8GB+ RAM recommended (for model training)

### Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd Syst-me-de-Pr-diction-DAX
   ```

2. **Create virtual environment**
   ```bash
   python -m venv venv

   # On Linux/Mac:
   source venv/bin/activate

   # On Windows:
   venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the application**
   ```bash
   streamlit run app/streamlit_app.py
   ```

5. **Open your browser** at `http://localhost:8501`

---

## 📊 Features Overview

### 1. Dashboard
- **Real-time prices** with daily changes
- **Next-day predictions** with confidence scores
- **Trading signals** (BUY/SELL/HOLD)
- **Technical indicators** overview
- **Interactive candlestick charts**

### 2. Technical Analysis
- **RSI (Relative Strength Index)**: Identify overbought/oversold conditions
- **MACD**: Trend-following momentum indicator
- **Stochastic Oscillator**: Momentum indicator comparing closing price to price range
- **Moving Averages**: SMA 20/50/200, EMA 12/26
- **Interactive charts** with zoom, pan, and hover details

### 3. Predictions
- **1-Day Ahead**: Single day forecast with confidence interval
- **7-Day Ahead**: Weekly forecast with uncertainty estimation
- **30-Day Ahead**: Monthly forecast for long-term planning
- **Confidence Intervals**: 95% prediction intervals using Monte Carlo Dropout
- **Model Performance Metrics**: RMSE, MAE, MAPE, Directional Accuracy

### 4. Model Training
- **Customizable Hyperparameters**:
  - Sequence length (30-90 days)
  - LSTM layer units
  - Dropout rate
  - Learning rate
  - Batch size and epochs
- **Real-time Training Progress**: Live updates during training
- **Training History Visualization**: Loss and accuracy curves
- **Test Set Evaluation**: Performance metrics on unseen data

### 5. Reports & Export
- **CSV Export**: Historical data and indicators
- **Summary Reports**: Text-based analysis reports
- **Custom Date Ranges**: Select specific periods for analysis

---

## 🧠 Model Architecture

The LSTM model uses a sophisticated architecture optimized for financial time series:

```
Input Layer (60 timesteps, 30+ features)
    ↓
LSTM Layer 1 (50 units, return_sequences=True)
    ↓
Dropout (0.2)
    ↓
LSTM Layer 2 (50 units, return_sequences=True)
    ↓
Dropout (0.2)
    ↓
LSTM Layer 3 (50 units)
    ↓
Dropout (0.2)
    ↓
Dense Layer (25 units, ReLU)
    ↓
Output Layer (1 unit, price prediction)
```

### Features Used

**Price Data:**
- Open, High, Low, Close, Volume
- Returns and log returns
- Volatility (rolling std)
- High-Low spread

**Technical Indicators:**
- RSI (14 periods)
- MACD (12, 26, 9)
- Stochastic (%K, %D)
- SMA (20, 50, 200)
- EMA (12, 26)

**Engineered Features:**
- On-Balance Volume (OBV)
- Average True Range (ATR)
- Volume Price Trend (VPT)
- Time features (day of week, month)

---

## ⚙️ Configuration

Edit `config/config.yaml` to customize:

```yaml
data:
  symbol: "^GDAXI"              # DAX index symbol
  start_date: "2015-01-01"     # Historical data start
  cache_expiry_hours: 24       # Cache refresh interval

model:
  architecture:
    lstm_layers: [50, 50, 50]  # Units per LSTM layer
    dropout_rate: 0.2          # Dropout for regularization
  training:
    learning_rate: 0.001       # Adam optimizer LR
    batch_size: 32             # Training batch size
    epochs: 100                # Maximum epochs

prediction:
  horizons: [1, 7, 30]         # Prediction horizons (days)
  confidence_level: 0.95       # CI confidence level

trading:
  signal_thresholds:
    buy:
      min_predicted_change: 0.5   # Min % change for BUY
      max_rsi: 40                 # Max RSI for BUY
    sell:
      min_predicted_change: -0.5  # Min % change for SELL
      min_rsi: 60                 # Min RSI for SELL
```

---

## 🧪 Testing

Run the test suite:

```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ -v --cov=src --cov-report=html

# Run specific test file
pytest tests/test_indicators.py -v
```

Test coverage includes:
- ✅ Technical indicator calculations
- ✅ Data preprocessing pipeline
- ✅ Sequence creation for LSTM
- ✅ Missing value handling
- ✅ Outlier detection
- ✅ Scaler persistence

---

## 📈 Usage Examples

### Programmatic Usage

```python
from src.data.fetcher import DataFetcher
from src.data.features import calculate_all_indicators
from src.models.lstm_model import LSTMModel
from src.models.predictor import Predictor

# 1. Fetch data
fetcher = DataFetcher(symbol="^GDAXI")
df = fetcher.fetch_data(start_date="2020-01-01")

# 2. Calculate indicators
df_with_indicators = calculate_all_indicators(df)

# 3. Load trained model
model = LSTMModel()
model.load_model("data/models/best_model.keras")

# 4. Make predictions
preprocessor = DataPreprocessor()
preprocessor.load_scaler("data/models/scaler.pkl")

predictor = Predictor(model, preprocessor)
prediction = predictor.predict_next_day(df_with_indicators)

print(f"Tomorrow's predicted price: €{prediction['prediction']:,.2f}")
print(f"Expected change: {prediction['change_percent']:+.2f}%")
print(f"Confidence: {prediction['confidence']:.1f}%")
```

### Training a New Model

```python
from src.data.preprocessor import DataPreprocessor
from src.models.lstm_model import LSTMModel

# Prepare data
preprocessor = DataPreprocessor(sequence_length=60)
X_train, y_train, X_val, y_val, X_test, y_test = preprocessor.fit_transform(df)

# Build model
model = LSTMModel()
model.build_model(input_shape=(60, df.shape[1]))

# Train
history = model.train(
    X_train, y_train,
    X_val, y_val,
    epochs=100,
    batch_size=32
)

# Evaluate
metrics = model.evaluate(X_test, y_test)
print(f"Test RMSE: {metrics['rmse']:.4f}")
print(f"Directional Accuracy: {metrics['directional_accuracy']:.1f}%")

# Save
model.save_model("data/models/my_model.keras")
preprocessor.save_scaler("data/models/my_scaler.pkl")
```

---

## 📊 Performance Metrics

The model is evaluated using multiple metrics:

| Metric | Description | Target |
|--------|-------------|--------|
| **RMSE** | Root Mean Squared Error | < 100 points |
| **MAE** | Mean Absolute Error | < 50 points |
| **MAPE** | Mean Absolute Percentage Error | < 2% |
| **Directional Accuracy** | % of correct direction predictions | > 55% |
| **R² Score** | Coefficient of determination | > 0.7 |

---

## 🔍 Technical Indicators Explained

### RSI (Relative Strength Index)
- **Range**: 0-100
- **Overbought**: > 70 (potential sell signal)
- **Oversold**: < 30 (potential buy signal)
- **Formula**: RSI = 100 - (100 / (1 + RS)), where RS = Avg Gain / Avg Loss

### MACD
- **Components**: MACD Line, Signal Line, Histogram
- **Bullish**: MACD crosses above Signal
- **Bearish**: MACD crosses below Signal
- **Formula**: MACD = EMA(12) - EMA(26), Signal = EMA(MACD, 9)

### Stochastic Oscillator
- **Range**: 0-100
- **Overbought**: > 80
- **Oversold**: < 20
- **Formula**: %K = (Close - Low14) / (High14 - Low14) * 100

---

## 🤝 Contributing

Contributions are welcome! Please follow these steps:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

### Development Guidelines

- Follow PEP 8 style guide
- Add type hints to all functions
- Write docstrings (Google style)
- Add tests for new features
- Update documentation

---

## ⚠️ Disclaimer

**This software is for educational and research purposes only.**

- **Not Financial Advice**: Predictions and signals should not be considered as financial advice
- **No Guarantees**: Past performance does not guarantee future results
- **Use at Your Own Risk**: Trading carries risk of financial loss
- **Do Your Research**: Always conduct your own analysis before making investment decisions

---

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 👥 Authors

- **AI Trading System** - Initial development

---

## 🙏 Acknowledgments

- **Yahoo Finance** for providing free financial data
- **TensorFlow/Keras** team for the excellent deep learning framework
- **Streamlit** for the amazing dashboard framework
- **Plotly** for interactive visualizations
- The open-source community for inspiration and tools

---

## 📞 Support

For questions, issues, or suggestions:

- **Issues**: Open an issue on GitHub
- **Documentation**: Check the code docstrings
- **Examples**: See `notebooks/` for Jupyter examples

---

## 🔮 Roadmap

Future enhancements planned:

- [ ] Multi-asset support (other indices, stocks)
- [ ] Ensemble models (combine multiple models)
- [ ] Reinforcement learning for trading strategy
- [ ] Automated daily reports via email
- [ ] Mobile-responsive dashboard
- [ ] Real-time data streaming
- [ ] Advanced backtesting with slippage and fees
- [ ] Integration with trading platforms

---

## 📚 Resources

**Learning Materials:**
- [LSTM Networks](https://colah.github.io/posts/2015-08-Understanding-LSTMs/)
- [Technical Analysis Guide](https://www.investopedia.com/technical-analysis-4689657)
- [Time Series Forecasting](https://www.tensorflow.org/tutorials/structured_data/time_series)

**APIs & Libraries:**
- [yfinance Documentation](https://pypi.org/project/yfinance/)
- [TensorFlow/Keras Docs](https://www.tensorflow.org/api_docs)
- [Streamlit Documentation](https://docs.streamlit.io/)

---

<div align="center">

**Made with ❤️ for algorithmic trading enthusiasts**

⭐ Star this repo if you find it useful!

</div>
