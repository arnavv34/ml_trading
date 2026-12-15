> ML Stock Trend Prediction & BacktestingComplete Architecture, Library & Quantitative ML Guide


Author: Arnavv Sinha  |  Repository: github.com/arnavv34/ml_trading

This project is an end-to-end quantitative machine learning system that predicts whether a stock or market index will close higher or lower after a chosen holding window (such as 5 trading days) and tests whether trading on those signals beats passive Buy-and-Hold after paying realistic transaction fees. Rather than memorizing raw price levels, the system transforms historical candles into scale-free technical, regime, and calendar indicators, trains an ensemble of diverse classifiers strictly in chronological order, and filters out low-conviction coin-flip days.


## 1. System Architecture & File Roles



| File | Role in the Project | Key Responsibilities |

| --- | --- | --- |

| core.py | The Brain / Quantitative Engine | Fetches and caches OHLCV data, builds 29 scale-free features, enforces purge-gapped time splits, trains Logistic Regression, Random Forest, XGBoost, and the Soft Voting Ensemble, runs cost-aware backtests, and proves empirical floors. |

| app.py | Interactive Web Dashboard | Streamlit front-end with searchable Indian & US ticker dropdown, prediction horizon selector, confidence threshold slider, offline synthetic mode, cached inference, equity curve chart, and clean model comparison table. |

| run.py | Headless CLI Report Generator | Command-line runner that evaluates all four models on any ticker and automatically exports results.csv, equity_curve.png, feature_importance.png, and test_cases.csv. |

| requirements.txt | Reproducible Environment | Pins the exact Python packages (yfinance, pandas, numpy, scikit-learn, xgboost, matplotlib, streamlit) so anyone cloning the GitHub repo can run it cleanly. |




## 2. How Every Python Library Works in Your Pipeline



| Library | What It Does Under the Hood | Why We Used It Here |

| --- | --- | --- |

| yfinance | Queries Yahoo Finance's market data endpoints and returns daily Open, High, Low, Close, and Volume (OHLCV) series adjusted for splits and dividends. | Zero API key required; supports NSE/BSE Indian symbols (.NS, ^NSEI, ^BSESN) alongside US equities. Local disk caching (.cache_yf/) cuts repeat loads from ~1.2s to ~1.5ms. |

| pandas | Provides time-indexed DataFrames and vectorized window operations (rolling(), ewm(), pct_change(), shift()) that align dates automatically. | Financial data is strictly time-ordered. pandas prevents misaligned dates and computes rolling indicators across thousands of trading days in milliseconds. |

| numpy | Executes low-level C/SIMD array math on contiguous float32/float64 blocks, trigonometric transforms, and cumulative products. | Converting feature frames to float32 arrays speeds up tree splitting in Random Forest and XGBoost while keeping memory footprint tiny. |

| scikit-learn | Supplies StandardScaler, Pipeline, LogisticRegression, RandomForestClassifier, VotingClassifier, and evaluation metrics (accuracy, precision, recall, Brier score). | Provides a unified .fit() / .predict_proba() interface so linear models and tree ensembles can be combined cleanly and evaluated without data leakage. |

| xgboost | Builds sequential gradient-boosted decision trees using histogram binning (tree_method='hist') and L1/L2 leaf penalties (reg_alpha, reg_lambda). | Captures subtle non-linear interactions between momentum, volatility, and regime indicators while regularization prevents overfitting to daily market noise. |

| matplotlib | Renders publication-ready line plots (cumulative ₹1 equity curves) and horizontal bar charts (feature importances). | Generates both interactive plots inside Streamlit and high-DPI PNG figures for reports and documentation. |

| streamlit | Turns Python scripts into reactive web apps with widgets, KPI metric cards, and @st.cache_data memoization. | Lets you demonstrate live model switching and confidence filtering in a browser without writing HTML, CSS, or JavaScript. |




## 3. Step-by-Step Pipeline Walkthrough



### Step A: Feature Engineering (29 Stationary Signals)


A raw NIFTY 50 price of 24,500 today versus 8,500 in 2016 cannot be compared directly by decision trees—a tree trained on prices below 12,000 has no split rules for 24,000. Every feature in core.py is therefore normalized into a scale-free ratio or oscillator:

Multi-Horizon Returns (ret1, ret2, ret3, ret5, ret10, ret20): Percentage price changes across 1-day to 1-month windows to capture short-term momentum and pullbacks.

Volatility & Noise Filters (vol10, vol_ratio, atr14, efficiency_ratio, skew10): Measures whether the market is calm or turbulent. Kaufman's Efficiency Ratio divides net directional movement by total path length—distinguishing clean trends from choppy sideways noise.

Mean-Reversion Oscillators (rsi14, rsi7, bb_pos, bb_width, zscore20, stoch_k, cci20): Quantifies when price is stretched too far above or below its 14-day or 20-day equilibrium, plus Bollinger Band width to detect volatility squeezes.

Trend & Long-Term Regime (macd_hist, sma20_dist, sma50_dist, sma200_dist, sma_cross): Compares current price against 20-, 50-, and 200-day moving averages so the ensemble knows whether the broader market is in a structural bull or bear regime.

Volume, Candle Microstructure & Calendar (rel_vol, candle_body, wick_balance, dow_sin, dow_cos, turn_of_month): Captures buying/selling pressure inside daily wicks, abnormal volume spikes, day-of-week cycles, and institutional turn-of-month fund flows.


### Step B: Causal Separation & Purge-Gapped Chronological Splits


Two subtle mistakes ruin most quantitative ML projects: random train/test shuffling and label overlap. In our codebase:

Strict Chronological Split: The first 80% of trading dates train the models; the most recent 20% serve as an untouched out-of-sample test set.

Purge Gap (k - horizon): When predicting 5 trading days ahead, the last 5 rows of the training set have forward targets that reach into the test period. Dropping a 5-row purge buffer between train and test guarantees zero future leakage.

Causal Live Inference: compute_features(df) runs without future shifts so the live dashboard always predicts using the true latest market candle rather than dropping the last 5 days.


### Step C: Why a Soft Voting Ensemble + Confidence Threshold?


Financial time series have a low signal-to-noise ratio. Combining three fundamentally different algorithms via probability averaging (Soft Voting) reduces variance:

Logistic Regression (with StandardScaler): Finds smooth linear relationships across standardized indicators and acts as a high-bias anchor against tree overfitting.

Random Forest (250 shallow trees, max_depth=5, min_samples_leaf=25): Averages many decorrelated decision trees trained on random feature subsets.

XGBoost (200 regularized trees, max_depth=3, L1/L2 penalties): Sequentially fits residual errors while penalizing overly complex splits.

Confidence Dead-Zone (Threshold = 0.55): Instead of trading on a weak 50.4% coin-flip probability and losing money to brokerage/slippage fees, the strategy only goes long when P(UP) >= 0.55 and stays in cash during low-conviction periods.


### Step D: Cost-Aware Backtesting & Mathematical Floors


Accuracy alone does not measure trading viability—getting 60% of tiny 0.1% days right while losing on three -2% crash days still loses money. backtest() simulates fractional multi-day position tranches, deducts 0.10% (COST = 0.001) on every change in position exposure, and compares Strategy Return, annualized Sharpe Ratio, and Maximum Drawdown against passive Buy-and-Hold. Meanwhile, prove_floor_and_benchmark() evaluates 100% of untouched test rows against three non-ML baselines: Random Coin Flip (50.0%), Momentum Persistence, and Always-Long Market Drift.


## 4. Key Concepts & Quick Defense Cheat Sheet



> Core Takeaways for Reviewing & Presenting the Project1. Why is accuracy ~51–56% instead of 95%? Under Weak-Form Market Efficiency, daily price movements are ~95% stochastic noise; any model claiming 90%+ daily accuracy has future data leakage.2. Why use Sharpe Ratio & Max Drawdown? Even when passive Buy-and-Hold rises in a bull run, filtering low-confidence days cuts Maximum Drawdown nearly in half (e.g., from -25.86% down to -13.32% on NIFTY 50).3. Why keep an offline synthetic mode? If internet access or Yahoo Finance is blocked during a demo, toggling 'Use synthetic data' runs the entire pipeline deterministically offline.
