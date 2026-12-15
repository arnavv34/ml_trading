# Stock Trend Predictor & Backtester

An educational quantitative machine-learning project that forecasts short-term (1–10 trading day) stock and index direction using a regularized ensemble (**Logistic Regression + Extra Trees + XGBoost**) with purged expanding-window walk-forward validation and out-of-sample backtesting.

> **Disclaimer:** Educational quantitative ML project — not financial advice.

## Features
- **24 strictly causal technical & calendar indicators** (multi-horizon returns, volatility & ATR, trend smoothness, RSI, Bollinger band position/width, MACD momentum shift, moving-average distances, relative volume, and turn-of-month effect).
- **Anti-overfitting regularization & diagnostics:** Shallow trees, high leaf/child constraints, strong L2/L1 penalties, recency sample weighting, and explicit train-vs-test gap tracking alongside 5-fold purged walk-forward validation.
- **Fast local caching & vectorized pipeline:** On-disk `yfinance` market cache (12-hour TTL) and single-pass ensemble evaluation across all 4 models.
- **Interactive Streamlit Dashboard (`app.py`):** Live signal banner, KPI cards with plain-English explanations, equity & drawdown charts, model comparison table, consensus vote breakdown, and top feature drivers.

## Setup
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage
### 1. Run CLI Evaluation & Generate Charts/CSVs
```bash
# Default NIFTY 50 index (^NSEI)
python run.py "^NSEI"

# Specific Yahoo Finance ticker
python run.py RELIANCE.NS

# Offline synthetic market data
python run.py SYNTHETIC
```
Outputs generated in the project root:
- `results.csv` — Out-of-sample accuracy, overfitting gap, calibration, return, Sharpe, and drawdown per model
- `test_cases.csv` — Sample out-of-sample predictions and confidence levels
- `equity_curve.png` — Out-of-sample strategy growth vs. Buy & Hold
- `feature_importance.png` — Ranked market indicators driving predictions

### 2. Launch the Interactive Dashboard
```bash
streamlit run app.py
```
Open `http://localhost:8501` in your browser.

## Project Structure
- `core.py` — Data loading/caching, causal feature engineering, regularized model definitions, purged splitting, walk-forward CV, and backtest scoring
- `run.py` — CLI runner that evaluates all models and exports CSVs and PNG charts
- `app.py` — Streamlit web dashboard
- `requirements.txt` — Python dependencies

## Realistic Expectations
Using daily OHLCV market data alone, out-of-sample directional accuracy typically sits around **52%–56%** because daily returns are noisy and omit external drivers (earnings surprises, macro policy, institutional flows, and options implied volatility). Tight regularization keeps the train–test gap small so results generalize rather than memorizing historical noise.
