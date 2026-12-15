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

## Performance & Anti-Overfitting Benchmarks
Measured on 100% of untouched out-of-sample test rows (`start="2012-01-01"`, zero rows skipped):

### Speed Optimization
All speed improvements apply uniformly across any ticker:

| Stage | Before | After | Speedup |
| :--- | :--- | :--- | :--- |
| Market Data Load (network vs. disk cache) | `~0.8s–5.0s` | `< 1 ms` | **800x–6,400x faster** |
| Model Pipeline (Legacy RF vs. Regularized Ensemble) | `~1.26s–1.28s` | `~0.38s` | **~3.3x–3.4x faster** |
| Full CLI Run (5-fold CV + test + charts) | `~14s–15s` | `~2.2s–2.6s` | **~5.8x faster** |

How this was achieved:
- Eliminated 4x redundant training by fitting the `VotingClassifier` once per split/fold (`evaluate_all`, `walk_forward_all`) and extracting fitted sub-estimators directly.
- Avoided threadpool spawn overhead on ~2,700-row datasets (`n_jobs=1`), switched feature matrices to `float32`, and removed double feature computation in `app.py`.
- Added 12-hour on-disk caching for market downloads (`load_data`) and `@st.cache_data` in the dashboard.

### Generalization & Backtest Quality (Before vs. After)
- **6-Ticker Walk-Forward CV** (`^NSEI`, `RELIANCE.NS`, `^BSESN`, `TCS.NS`, `INFY.NS`, `^GSPC` training splits): Tightening L2/tree regularization (`LogisticRegression(alpha=100.0)`, `ExtraTreesClassifier(max_depth=3, min_samples_leaf=80)`, `XGBClassifier(max_depth=2, n_estimators=60, min_child_weight=60, reg_alpha=3.0, reg_lambda=25.0)`) and pruning 5 noisy calendar/candle indicators (`29 → 24` features) cut the train–validation overfitting gap from **`+17.23%` → `+3.25%`**, raised CV accuracy from **`54.29%` → `55.45%`**, and improved Brier calibration from **`0.2537` → `0.2467`**.

| Ticker | Stage | Test Rows | Overall Acc | Strategy Return | Sharpe | Max Drawdown |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `^NSEI` | Before (`1d Legacy RF`, thresh `0.50`) | 695 | 51.08% | -11.27% | -0.32 | -25.77% |
| `^NSEI` | After (`5d Ensemble`, thresh `0.55`) | 694 | **52.16%** | **+13.10%** | **0.40** | **-15.77%** |
| `RELIANCE.NS` | Before (`1d Legacy RF`, thresh `0.50`) | 698 | 48.71% | -30.32% | -0.66 | -31.37% |
| `RELIANCE.NS` | After (`5d Ensemble`, thresh `0.55`) | 697 | **50.36%** | **-0.95%** | **0.06** | **-18.45%** |

Reproduce anytime with:
```bash
python core.py
```

