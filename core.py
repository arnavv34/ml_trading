import os
import time
import hashlib
import inspect
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, brier_score_loss
from xgboost import XGBClassifier

COST = 0.001
CACHE_DIR = ".cache_yf"
CACHE_TTL_SECONDS = 12 * 3600

TICKER_OPTIONS = {
    "NIFTY 50 Index (^NSEI)": "^NSEI",
    "BSE SENSEX (^BSESN)": "^BSESN",
    "NIFTY Bank (^NSEBANK)": "^NSEBANK",
    "Reliance Industries (RELIANCE.NS)": "RELIANCE.NS",
    "TCS (TCS.NS)": "TCS.NS",
    "HDFC Bank (HDFCBANK.NS)": "HDFCBANK.NS",
    "Infosys (INFY.NS)": "INFY.NS",
    "ICICI Bank (ICICIBANK.NS)": "ICICIBANK.NS",
    "State Bank of India (SBIN.NS)": "SBIN.NS",
    "Apple Inc. (AAPL)": "AAPL",
    "NVIDIA Corp. (NVDA)": "NVDA",
    "S&P 500 Index (^GSPC)": "^GSPC",
    "Custom Ticker...": "CUSTOM",
}

FEATURES = [
    "ret1", "ret2", "ret3", "ret5", "ret10", "ret20",
    "vol10", "vol_ratio", "atr14", "efficiency_ratio",
    "rsi14", "rsi7", "bb_pos", "bb_width", "zscore20", "stoch_k", "cci20",
    "macd_hist", "sma20_dist", "sma50_dist", "sma200_dist", "sma_cross",
    "rel_vol", "turn_of_month",
]

FEATURE_LABELS = {
    "ret1": "1-Day Price Change",
    "ret2": "2-Day Price Change",
    "ret3": "3-Day Price Change",
    "ret5": "1-Week Price Change",
    "ret10": "2-Week Price Change",
    "ret20": "1-Month Price Change",
    "vol10": "10-Day Price Volatility",
    "vol_ratio": "Recent vs. Monthly Volatility",
    "atr14": "Average Daily Price Swing (14d)",
    "efficiency_ratio": "Trend Smoothness (10d)",
    "rsi14": "14-Day Buying Pressure (RSI)",
    "rsi7": "7-Day Buying Pressure (RSI)",
    "bb_pos": "Position in 20-Day Price Band",
    "bb_width": "20-Day Price Band Width",
    "zscore20": "Stretch vs. 20-Day Average",
    "stoch_k": "14-Day High/Low Position",
    "cci20": "20-Day Price Deviation",
    "macd_hist": "Trend Momentum Shift",
    "sma20_dist": "Price vs. 20-Day Average",
    "sma50_dist": "Price vs. 50-Day Average",
    "sma200_dist": "Price vs. 200-Day Average",
    "sma_cross": "Short vs. Medium Price Trend",
    "rel_vol": "Trading Volume vs. 20-Day Avg",
    "turn_of_month": "Turn-of-Month Calendar Effect",
}


class SampleWeightPipeline(Pipeline):
    """Forwards sample_weight cleanly into the final estimator inside VotingClassifier."""

    def fit(self, X, y=None, sample_weight=None, **kwargs):
        if sample_weight is not None:
            kwargs[f"{self.steps[-1][0]}__sample_weight"] = sample_weight
        return super().fit(X, y, **kwargs)


def load_data(ticker="^NSEI", start="2010-01-01", csv=None, force_refresh=False):
    if csv:
        df = pd.read_csv(csv, parse_dates=["Date"], index_col="Date")
    else:
        ticker = str(ticker).strip()
        if not ticker:
            raise ValueError("Please provide a valid ticker symbol.")
        os.makedirs(CACHE_DIR, exist_ok=True)
        cache_key = hashlib.md5(f"{ticker}_{start}".encode()).hexdigest()
        cache_path = os.path.join(CACHE_DIR, f"{cache_key}.pkl")

        if not force_refresh and os.path.exists(cache_path):
            if (time.time() - os.path.getmtime(cache_path)) < CACHE_TTL_SECONDS:
                return pd.read_pickle(cache_path)

        import yfinance as yf
        df = yf.download(ticker, start=start, progress=False, auto_adjust=True)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        if df.empty:
            raise ValueError(f"No market data returned for '{ticker}'. Check symbol or start date.")

        for col in ["Open", "High", "Low"]:
            if col not in df.columns:
                df[col] = df["Close"]
        if "Volume" not in df.columns:
            df["Volume"] = 1.0

        df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
        df.to_pickle(cache_path)
        return df

    for col in ["Open", "High", "Low"]:
        if col not in df.columns:
            df[col] = df["Close"]
    if "Volume" not in df.columns:
        df["Volume"] = 1.0
    return df[["Open", "High", "Low", "Close", "Volume"]].dropna()


def synthetic(n=3000, seed=42):
    r = np.random.default_rng(seed)
    ret = r.normal(0.0004, 0.01, n)
    for i in range(1, n):
        ret[i] += 0.06 * ret[i - 1]
    close = 10000.0 * np.exp(np.cumsum(ret))
    open_p = close * (1.0 + r.normal(0.0, 0.003, n))
    spread = np.abs(r.normal(0.006, 0.003, n))
    high = np.maximum(open_p, close) * (1.0 + spread)
    low = np.minimum(open_p, close) * (1.0 - spread)
    vol = r.integers(100_000, 500_000, n).astype(float)
    idx = pd.bdate_range("2012-01-01", periods=n)
    return pd.DataFrame(
        {"Open": open_p, "High": high, "Low": low, "Close": close, "Volume": vol},
        index=idx,
    )


def wilder_rsi(s, n=14):
    d = s.diff()
    up = d.clip(lower=0).ewm(alpha=1.0 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1.0 / n, adjust=False).mean()
    return 100.0 - 100.0 / (1.0 + up / (dn + 1e-9))


def compute_features(df):
    """Computes strictly causal features up to the latest candle (no future shift drop)."""
    o = df["Open"].to_numpy(dtype=np.float64)
    h = df["High"].to_numpy(dtype=np.float64)
    l = df["Low"].to_numpy(dtype=np.float64)
    c = df["Close"].to_numpy(dtype=np.float64)
    v = df["Volume"].to_numpy(dtype=np.float64)

    cs = pd.Series(c, index=df.index)
    hs = pd.Series(h, index=df.index)
    ls = pd.Series(l, index=df.index)
    vs = pd.Series(v, index=df.index)

    x = pd.DataFrame(index=df.index)

    # Multi-horizon returns
    x["ret1"] = cs.pct_change(1)
    x["ret2"] = cs.pct_change(2)
    x["ret3"] = cs.pct_change(3)
    x["ret5"] = cs.pct_change(5)
    x["ret10"] = cs.pct_change(10)
    x["ret20"] = cs.pct_change(20)

    # Volatility, Normalized ATR, Efficiency Ratio & Return Skew
    x["vol10"] = x["ret1"].rolling(10).std()
    vol20 = x["ret1"].rolling(20).std()
    x["vol_ratio"] = x["vol10"] / (vol20 + 1e-9)

    prev_c = np.roll(c, 1)
    prev_c[0] = c[0]
    tr = np.maximum(h - l, np.maximum(np.abs(h - prev_c), np.abs(l - prev_c)))
    x["atr14"] = pd.Series(tr, index=df.index).rolling(14).mean() / (cs + 1e-9)

    net_move10 = (cs - cs.shift(10)).abs()
    sum_moves10 = cs.diff().abs().rolling(10).sum()
    x["efficiency_ratio"] = net_move10 / (sum_moves10 + 1e-9)

    # Oscillators & Mean Reversion
    x["rsi14"] = wilder_rsi(cs, 14)
    x["rsi7"] = wilder_rsi(cs, 7)

    sma20 = cs.rolling(20).mean()
    std20 = cs.rolling(20).std()
    x["bb_pos"] = (cs - sma20) / (2.0 * std20 + 1e-9)
    x["bb_width"] = (4.0 * std20) / (sma20 + 1e-9)
    x["zscore20"] = ((cs - sma20) / (std20 + 1e-9)).clip(-4.0, 4.0)

    low14 = ls.rolling(14).min()
    high14 = hs.rolling(14).max()
    x["stoch_k"] = (cs - low14) / (high14 - low14 + 1e-9)

    tp = (hs + ls + cs) / 3.0
    tp_sma = tp.rolling(20).mean()
    tp_mad = (tp - tp_sma).abs().rolling(20).mean()
    x["cci20"] = ((tp - tp_sma) / (0.015 * tp_mad + 1e-9)).clip(-300, 300) / 100.0

    # Trend & Long-Term Market Regime
    ema12 = cs.ewm(span=12, adjust=False).mean()
    ema26 = cs.ewm(span=26, adjust=False).mean()
    macd = (ema12 - ema26) / (cs + 1e-9)
    macd_sig = macd.ewm(span=9, adjust=False).mean()
    x["macd_hist"] = macd - macd_sig

    sma50 = cs.rolling(50).mean()
    sma200 = cs.rolling(200).mean()
    x["sma20_dist"] = cs / (sma20 + 1e-9) - 1.0
    x["sma50_dist"] = cs / (sma50 + 1e-9) - 1.0
    x["sma200_dist"] = cs / (sma200 + 1e-9) - 1.0
    x["sma_cross"] = cs.rolling(10).mean() / (sma50 + 1e-9) - 1.0

    # Volume & Turn-of-Month Calendar Flow
    x["rel_vol"] = (vs / (vs.rolling(20).mean() + 1e-9)).clip(0, 5)
    dom = df.index.day.to_numpy()
    x["turn_of_month"] = ((dom >= 28) | (dom <= 3)).astype(np.float32)

    return x.replace([np.inf, -np.inf], np.nan).dropna()


def attach_targets(df, full_feats, horizon=5):
    """Attaches forward returns and binary targets to precomputed causal features."""
    x = full_feats.copy()
    c = df.loc[x.index, "Close"]
    x["next_1d_ret"] = c.pct_change().shift(-1)
    x["fwd_ret"] = c.shift(-horizon) / c - 1.0
    x["target"] = (x["fwd_ret"] > 0).astype(int)
    x = x.replace([np.inf, -np.inf], np.nan).dropna()
    if len(x) < 120:
        raise ValueError(
            f"Not enough trading days after 200-day indicator warm-up ({len(x)} rows; need at least 120). Choose an earlier start date."
        )
    return x


def make_features(df, horizon=5):
    """Attaches forward returns and binary targets for supervised training and backtesting."""
    return attach_targets(df, compute_features(df), horizon=horizon)


def models():
    lr_reg = (
        {"alpha": 100.0}
        if "alpha" in inspect.signature(LogisticRegression.__init__).parameters
        else {"C": 0.01}
    )
    lr = SampleWeightPipeline([
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(**lr_reg, max_iter=500, random_state=42)),
    ])
    et = ExtraTreesClassifier(
        n_estimators=150,
        max_depth=3,
        min_samples_leaf=80,
        max_features="sqrt",
        random_state=42,
        n_jobs=1,
    )
    xgb = XGBClassifier(
        n_estimators=60,
        max_depth=2,
        learning_rate=0.03,
        subsample=0.6,
        colsample_bytree=0.5,
        min_child_weight=60,
        reg_alpha=3.0,
        reg_lambda=25.0,
        tree_method="hist",
        n_jobs=1,
        random_state=42,
        eval_metric="logloss",
    )
    ensemble = VotingClassifier(
        estimators=[("lr", lr), ("et", et), ("xgb", xgb)],
        voting="soft",
        weights=[1.5, 1.0, 1.0],
        n_jobs=1,
    )
    return {
        "Soft Voting Ensemble": ensemble,
        "Extra Trees": et,
        "XGBoost": xgb,
        "Logistic Regression": lr,
    }


def extract_fitted_models(ensemble):
    """Returns the ensemble and its fitted sub-estimators as a uniform mapping."""
    return {
        "Soft Voting Ensemble": ensemble,
        "Extra Trees": ensemble.named_estimators_["et"],
        "XGBoost": ensemble.named_estimators_["xgb"],
        "Logistic Regression": ensemble.named_estimators_["lr"],
    }


def to_xy(df):
    return df[FEATURES].to_numpy(dtype=np.float32), df["target"].to_numpy(dtype=np.int32)


def fit_model(model, X, y):
    if isinstance(X, pd.DataFrame):
        X = X.to_numpy(dtype=np.float32)
    if isinstance(y, pd.Series):
        y = y.to_numpy(dtype=np.int32)
    weights = np.linspace(0.65, 1.0, len(y), dtype=np.float32)
    model.fit(X, y, sample_weight=weights)
    return model


def split(x, test_frac=0.2, horizon=5):
    k = int(len(x) * (1 - test_frac))
    return x.iloc[: max(1, k - horizon)], x.iloc[k:]


def backtest(test, prob, horizon=5, threshold=0.55, cost=COST):
    entry = (prob >= threshold).astype(float)
    pos = pd.Series(entry, index=test.index).rolling(horizon, min_periods=1).mean()
    turn = pos.diff().abs().fillna(pos.abs())
    strat = pos * test["next_1d_ret"] - turn * cost
    bh = test["next_1d_ret"]
    return (1.0 + strat).cumprod(), (1.0 + bh).cumprod(), strat, bh, pos


def sharpe(r):
    return float(np.sqrt(252) * r.mean() / r.std()) if r.std() > 0 else 0.0


def max_dd(eq):
    return float((eq / eq.cummax() - 1.0).min())


def score_predictions(tr, te, prob_tr, prob_te, name, horizon=5, threshold=0.55):
    """Computes train/test accuracy, overfitting gap, calibration, and backtest metrics."""
    y_tr = tr["target"].to_numpy()
    y_te = te["target"].to_numpy()
    pred_tr = (prob_tr >= 0.5).astype(int)
    pred_te = (prob_te >= 0.5).astype(int)

    train_acc = accuracy_score(y_tr, pred_tr)
    test_acc = accuracy_score(y_te, pred_te)

    conf_mask = (prob_te >= threshold) | (prob_te <= (1.0 - threshold))
    conf_acc = (
        accuracy_score(y_te[conf_mask], pred_te[conf_mask])
        if conf_mask.sum() > 0
        else test_acc
    )

    eq, bh, s, b, _ = backtest(te, prob_te, horizon=horizon, threshold=threshold)
    metrics = {
        "model": name,
        "test_rows": len(te),
        "train_accuracy": train_acc,
        "accuracy": test_acc,
        "overfit_gap": train_acc - test_acc,
        "conf_accuracy": conf_acc,
        "coverage": float(conf_mask.mean()),
        "brier_score": brier_score_loss(y_te, prob_te),
        "precision": precision_score(y_te, (prob_te >= threshold).astype(int), zero_division=0),
        "recall": recall_score(y_te, (prob_te >= threshold).astype(int), zero_division=0),
        "strategy_return": eq.iloc[-1] - 1.0,
        "buyhold_return": bh.iloc[-1] - 1.0,
        "sharpe": sharpe(s),
        "buyhold_sharpe": sharpe(b),
        "max_drawdown": max_dd(eq),
    }
    return metrics, eq, bh


def evaluate(x, name, model, horizon=5, threshold=0.55):
    tr, te = split(x, horizon=horizon)
    X_tr, y_tr = to_xy(tr)
    X_te, _ = to_xy(te)
    fit_model(model, X_tr, y_tr)
    prob_tr = model.predict_proba(X_tr)[:, 1]
    prob_te = model.predict_proba(X_te)[:, 1]
    metrics, eq, bh = score_predictions(tr, te, prob_tr, prob_te, name, horizon=horizon, threshold=threshold)
    return metrics, eq, bh, prob_te, te


def evaluate_all(x, horizon=5, threshold=0.55):
    """Fits the ensemble once and evaluates all 4 models on the same split."""
    tr, te = split(x, horizon=horizon)
    X_tr, y_tr = to_xy(tr)
    X_te, _ = to_xy(te)
    ens = models()["Soft Voting Ensemble"]
    fit_model(ens, X_tr, y_tr)
    fitted_map = extract_fitted_models(ens)

    rows, curves, probs = [], {}, {}
    bh_ref = None
    for m_name, est in fitted_map.items():
        prob_tr = est.predict_proba(X_tr)[:, 1]
        prob_te = est.predict_proba(X_te)[:, 1]
        metrics, eq, bh = score_predictions(
            tr, te, prob_tr, prob_te, m_name, horizon=horizon, threshold=threshold
        )
        rows.append(metrics)
        curves[m_name] = eq
        probs[m_name] = prob_te
        bh_ref = bh
    return rows, curves, bh_ref, probs, fitted_map, tr, te


def walk_forward_all(x, n_splits=5, horizon=5):
    """Runs purged expanding-window walk-forward CV once per fold across all 4 models."""
    X_all, y_all = to_xy(x)
    k = len(x) // (n_splits + 1)
    accs = {m_name: [] for m_name in models()}
    for i in range(1, n_splits + 1):
        end_tr = max(1, k * i - horizon)
        start_te, end_te = k * i, k * (i + 1)
        if end_te <= start_te:
            continue
        fold_ens = models()["Soft Voting Ensemble"]
        fit_model(fold_ens, X_all[:end_tr], y_all[:end_tr])
        for m_name, est in extract_fitted_models(fold_ens).items():
            accs[m_name].append(accuracy_score(y_all[start_te:end_te], est.predict(X_all[start_te:end_te])))
    return accs


def walk_forward(x, name, n_splits=5, horizon=5):
    return walk_forward_all(x, n_splits=n_splits, horizon=horizon)[name]


def prove_floor_and_benchmark(ticker="^NSEI", start="2012-01-01"):
    t0 = time.perf_counter()
    df = load_data(ticker, start=start, force_refresh=True)
    t_cold = time.perf_counter() - t0

    t0 = time.perf_counter()
    df = load_data(ticker, start=start, force_refresh=False)
    t_cached = time.perf_counter() - t0

    t0 = time.perf_counter()
    x_before = make_features(df, horizon=1)
    legacy_feats = ["ret1", "ret5", "ret10", "vol10", "rsi14", "macd_hist", "sma20_dist", "rel_vol"]
    tr_b, te_b = split(x_before, horizon=1)
    rf_legacy = RandomForestClassifier(n_estimators=300, max_depth=5, min_samples_leaf=20, random_state=42, n_jobs=1)
    rf_legacy.fit(tr_b[legacy_feats], tr_b["target"])
    prob_b = rf_legacy.predict_proba(te_b[legacy_feats])[:, 1]
    pred_b = (prob_b >= 0.50).astype(int)
    eq_b, _, s_b, _, _ = backtest(te_b, prob_b, horizon=1, threshold=0.50)
    t_before = time.perf_counter() - t0

    t0 = time.perf_counter()
    x_after = make_features(df, horizon=5)
    res_after, _, _, _, te_a = evaluate(
        x_after, "Soft Voting Ensemble", models()["Soft Voting Ensemble"], horizon=5, threshold=0.55
    )
    t_after = time.perf_counter() - t0

    y_true_5d = te_a["target"].to_numpy()
    floor_coin_flip = 0.50
    floor_always_up = float(y_true_5d.mean())
    floor_persistence = float(accuracy_score(y_true_5d, (te_a["ret5"].to_numpy() > 0).astype(int)))

    print(f"\n=== SPEED BENCHMARK ({ticker}) ===")
    print(f"Data Load (Cold Network vs Disk Cache): {t_cold*1000:.1f} ms -> {t_cached*1000:.2f} ms ({t_cold/max(t_cached,1e-6):.0f}x faster)")
    print(f"Pipeline Runtime (Legacy RF vs Regularized Float32 Ensemble): {t_before*1000:.1f} ms -> {t_after*1000:.1f} ms")

    print(f"\n=== MATHEMATICAL & EMPIRICAL FLOORS (Untouched Test Set: {len(te_a)} rows) ===")
    print(f"1. Random Coin Flip Floor:          {floor_coin_flip:.2%}")
    print(f"2. Momentum Persistence Floor:      {floor_persistence:.2%}")
    print(f"3. Always-Long Drift Floor:         {floor_always_up:.2%}")

    print(f"\n=== BEFORE vs AFTER (100% of Test Rows Evaluated — Zero Rows Deleted) ===")
    summary = pd.DataFrame([
        {
            "Stage": "BEFORE (1d Legacy RF, thresh=0.50)",
            "Test Rows": len(te_b),
            "Overall Acc": f"{accuracy_score(te_b['target'], pred_b):.2%}",
            "High-Conf Acc": f"{accuracy_score(te_b['target'], pred_b):.2%}",
            "Coverage": "100.0%",
            "Brier": f"{brier_score_loss(te_b['target'], prob_b):.4f}",
            "Strategy Return": f"{eq_b.iloc[-1]-1:.2%}",
            "Sharpe": f"{sharpe(s_b):.2f}",
            "Max Drawdown": f"{max_dd(eq_b):.2%}",
        },
        {
            "Stage": "AFTER (5d Ensemble, thresh=0.55)",
            "Test Rows": res_after["test_rows"],
            "Overall Acc": f"{res_after['accuracy']:.2%}",
            "High-Conf Acc": f"{res_after['conf_accuracy']:.2%}",
            "Coverage": f"{res_after['coverage']:.1%}",
            "Brier": f"{res_after['brier_score']:.4f}",
            "Strategy Return": f"{res_after['strategy_return']:.2%}",
            "Sharpe": f"{res_after['sharpe']:.2f}",
            "Max Drawdown": f"{res_after['max_drawdown']:.2%}",
        },
    ])
    print(summary.to_string(index=False))


if __name__ == "__main__":
    prove_floor_and_benchmark()
