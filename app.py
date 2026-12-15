import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from core import (
    TICKER_OPTIONS,
    FEATURES,
    FEATURE_LABELS,
    load_data,
    synthetic,
    compute_features,
    attach_targets,
    models,
    extract_fitted_models,
    to_xy,
    fit_model,
    split,
    score_predictions,
    walk_forward_all,
)

MODEL_DISPLAY = {
    "Soft Voting Ensemble": "Combined Ensemble (Recommended)",
    "Extra Trees": "Extra Trees",
    "XGBoost": "XGBoost",
    "Logistic Regression": "Logistic Regression",
}

st.set_page_config(
    page_title="ML Stock Trend Predictor",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.6rem; padding-bottom: 2rem; }
    div[data-testid="stMetric"] {
        background: rgba(128, 128, 128, 0.08);
        border: 1px solid rgba(128, 128, 128, 0.18);
        border-radius: 10px;
        padding: 0.85rem 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Stock Trend Predictor & Backtester")
st.caption("Combines 3 regularized ML models • Tested across past market periods • Educational project, not financial advice.")

if "refresh_nonce" not in st.session_state:
    st.session_state.refresh_nonce = 0

st.sidebar.header("Settings")
selected_label = st.sidebar.selectbox("Stock / Market Index", list(TICKER_OPTIONS.keys()), index=0)
if TICKER_OPTIONS[selected_label] == "CUSTOM":
    ticker = st.sidebar.text_input("Yahoo Finance Symbol", value="TATAMOTORS.NS").strip().upper()
    if not ticker:
        st.warning("Enter a Yahoo Finance symbol in the sidebar to run predictions.")
        st.stop()
else:
    ticker = TICKER_OPTIONS[selected_label]

start = st.sidebar.text_input("History Start Date (YYYY-MM-DD)", "2012-01-01")
horizon = st.sidebar.selectbox("Forecast Window (Trading Days)", [5, 3, 1, 10], index=0)
threshold = st.sidebar.slider("Minimum Confidence to Trade", 0.50, 0.62, 0.55, 0.01)
model_names = list(models().keys())
name = st.sidebar.selectbox(
    "Model to Display",
    model_names,
    index=0,
    format_func=lambda m: MODEL_DISPLAY.get(m, m),
)
use_syn = st.sidebar.checkbox("Use offline sample data (synthetic)")

if st.sidebar.button("Refresh Market Data", use_container_width=True):
    st.session_state.refresh_nonce += 1


@st.cache_data(show_spinner="Training & testing models on historical data...")
def run_cached_pipeline(t, s, h, syn, refresh_nonce):
    df = synthetic() if syn else load_data(t, s, force_refresh=(refresh_nonce > 0))
    full_feats = compute_features(df)
    x = attach_targets(df, full_feats, horizon=h)
    tr, te = split(x, horizon=h)

    X_tr, y_tr = to_xy(tr)
    X_te, _ = to_xy(te)

    ens = models()["Soft Voting Ensemble"]
    fit_model(ens, X_tr, y_tr)
    fitted_map = extract_fitted_models(ens)

    train_probs = {
        m_name: est.predict_proba(X_tr)[:, 1]
        for m_name, est in fitted_map.items()
    }
    test_probs = {
        m_name: est.predict_proba(X_te)[:, 1]
        for m_name, est in fitted_map.items()
    }

    wf_lists = walk_forward_all(x, n_splits=5, horizon=h)
    wf_means = {m_name: sum(scores) / len(scores) for m_name, scores in wf_lists.items()}

    # Fit live model on 100% of labeled history, then score the true latest candle
    X_all, y_all = to_xy(x)
    live_ens = models()["Soft Voting Ensemble"]
    fit_model(live_ens, X_all, y_all)
    live_map = extract_fitted_models(live_ens)

    latest_X = full_feats.iloc[[-1]][FEATURES].to_numpy(dtype=np.float32)
    live_probs = {
        m_name: float(est.predict_proba(latest_X)[0, 1])
        for m_name, est in live_map.items()
    }
    tree_imp = pd.Series(
        live_map["Extra Trees"].feature_importances_,
        index=[FEATURE_LABELS[f] for f in FEATURES],
    ).sort_values()

    return (
        full_feats.index[-1].date(),
        len(x),
        x.index[0].date(),
        tr,
        te,
        train_probs,
        test_probs,
        wf_means,
        live_probs,
        tree_imp,
    )


try:
    (
        latest_date,
        total_rows,
        first_date,
        tr,
        te,
        train_probs,
        test_probs,
        wf_means,
        live_probs,
        tree_imp,
    ) = run_cached_pipeline(
        ticker, start, horizon, use_syn, st.session_state.refresh_nonce
    )
except Exception as err:
    st.error(f"Could not load data: {err}")
    st.stop()

st.sidebar.caption(f"{total_rows:,} trading days • {first_date} to {latest_date} • {len(FEATURES)} price indicators")

all_rows = []
selected_artifacts = None
for m_name in test_probs:
    row, eq, bh = score_predictions(
        tr,
        te,
        train_probs[m_name],
        test_probs[m_name],
        m_name,
        horizon=horizon,
        threshold=threshold,
    )
    row["wf_acc"] = wf_means[m_name]
    all_rows.append(row)
    if m_name == name:
        selected_artifacts = (row, eq, bh)

res, eq, bh = selected_artifacts
latest_prob = live_probs[name]
display_name = MODEL_DISPLAY.get(name, name)

if latest_prob >= threshold:
    st.success(f"**{horizon}-Day Outlook after {latest_date} ({display_name}):** BULLISH — Buy Signal ({latest_prob:.1%} chance of going UP ≥ {threshold:.0%} threshold)")
elif latest_prob <= (1.0 - threshold):
    st.error(f"**{horizon}-Day Outlook after {latest_date} ({display_name}):** BEARISH — Stay in Cash ({1.0 - latest_prob:.1%} chance of going DOWN ≥ {threshold:.0%} threshold)")
else:
    st.info(f"**{horizon}-Day Outlook after {latest_date} ({display_name}):** NEUTRAL — No Strong Signal ({latest_prob:.1%} chance of going UP; below {threshold:.0%} threshold)")

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric(
    "Rolling Past Accuracy",
    f"{res['wf_acc']:.2%}",
    f"Recent Test: {res['accuracy']:.2%}",
    help="Average accuracy when tested step-by-step across 5 past market periods (never peeking ahead).",
)
c2.metric(
    "Overfitting Check",
    f"{res['overfit_gap']:+.2%}",
    f"Train {res['train_accuracy']:.1%} vs Test {res['accuracy']:.1%}",
    delta_color="off",
    help="Gap between training accuracy and unseen-test accuracy. Lower means the model generalizes instead of memorizing past noise.",
)
c3.metric(
    "Strategy Return",
    f"{res['strategy_return']:.2%}",
    f"Worst Drop: {res['max_drawdown']:.2%}",
    delta_color="off",
    help="Total return on the recent unseen test period following BUY signals above your confidence threshold (includes 0.1% trading cost).",
)
c4.metric(
    "Buy & Hold Return",
    f"{res['buyhold_return']:.2%}",
    f"Days Traded: {res['coverage']:.1%}",
    delta_color="off",
    help="Total return from simply holding the stock over the same recent test period.",
)
c5.metric(
    "Risk-Adjusted Score",
    f"{res['sharpe']:.2f}",
    f"Buy & Hold: {res['buyhold_sharpe']:.2f}",
    help="Sharpe ratio (return per unit of volatility). Higher means smoother returns.",
)

tab_chart, tab_table, tab_live = st.tabs([
    "Performance Over Time",
    "Compare Models",
    "Today's Signal & Top Drivers",
])


def style_dark_axes(fig, axes):
    fig.patch.set_facecolor("#0E1117")
    for ax in axes:
        ax.set_facecolor("#161B22")
        ax.tick_params(colors="#C9D1D9", labelsize=9)
        ax.xaxis.label.set_color("#C9D1D9")
        ax.yaxis.label.set_color("#C9D1D9")
        ax.title.set_color("#F0F6FC")
        ax._left_title.set_color("#F0F6FC")
        ax._right_title.set_color("#F0F6FC")
        for spine in ax.spines.values():
            spine.set_color("#30363D")
        ax.grid(color="#30363D", alpha=0.55, linestyle="--", linewidth=0.6)


with tab_chart:
    dd_strat = eq / eq.cummax() - 1.0
    dd_bh = bh / bh.cummax() - 1.0

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(11, 5.4), sharex=True, gridspec_kw={"height_ratios": [2.4, 1.0]}
    )
    style_dark_axes(fig, [ax1, ax2])

    ax1.plot(eq, label=f"{display_name} (Conf ≥ {threshold:.0%})", color="#58A6FF", linewidth=2.0)
    ax1.plot(bh, label="Buy & Hold", linestyle="--", color="#9CA3AF", linewidth=1.4, alpha=0.9)
    ax1.set_ylabel("Value of ₹1")
    ax1.set_title(
        f"Growth of ₹1: Model Strategy vs. Buy & Hold ({ticker}, {horizon}-Day Forecast)",
        loc="left",
        fontsize=11,
        pad=10,
        color="#F0F6FC",
    )
    leg = ax1.legend(facecolor="#0E1117", edgecolor="#30363D", labelcolor="#E6EDF3", frameon=True)
    leg.get_frame().set_alpha(0.9)

    ax2.fill_between(dd_strat.index, dd_strat * 100.0, 0.0, color="#F85149", alpha=0.35, label="Strategy Drop")
    ax2.plot(dd_strat * 100.0, color="#F85149", linewidth=1.1)
    ax2.plot(dd_bh * 100.0, color="#9CA3AF", linestyle="--", linewidth=1.0, alpha=0.75, label="Buy & Hold Drop")
    ax2.set_ylabel("Drop from Peak %")
    ax2.legend(loc="lower left", facecolor="#0E1117", edgecolor="#30363D", labelcolor="#E6EDF3", fontsize=8)

    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

with tab_table:
    raw_df = pd.DataFrame(all_rows)
    display_df = pd.DataFrame({
        "Model": raw_df["model"].map(lambda m: MODEL_DISPLAY.get(m, m)),
        "Rolling Acc": raw_df["wf_acc"].map("{:.2%}".format),
        "Recent Test Acc": raw_df["accuracy"].map("{:.2%}".format),
        "Overfit Gap": raw_df["overfit_gap"].map("{:+.2%}".format),
        "High-Conf Acc": raw_df["conf_accuracy"].map("{:.2%}".format),
        "Days Traded": raw_df["coverage"].map("{:.1%}".format),
        "Strategy Return": raw_df["strategy_return"].map("{:.2%}".format),
        "Buy & Hold": raw_df["buyhold_return"].map("{:.2%}".format),
        "Risk Score": raw_df["sharpe"].map("{:.2f}".format),
        "Worst Drop": raw_df["max_drawdown"].map("{:.2%}".format),
    })
    st.dataframe(display_df, width="stretch", hide_index=True)

with tab_live:
    left, right = st.columns([1.0, 1.35])
    with left:
        st.markdown(f"#### Model Predictions for {latest_date}")
        consensus_rows = []
        for m_name, p in live_probs.items():
            if p >= threshold:
                sig = "BUY / UP"
            elif p <= (1.0 - threshold):
                sig = "CASH / DOWN"
            else:
                sig = "NEUTRAL"
            consensus_rows.append({
                "Model": MODEL_DISPLAY.get(m_name, m_name),
                "Chance of Up": f"{p:.1%}",
                "Signal": sig,
                "Confidence": f"{max(p, 1.0 - p):.1%}",
            })
        st.dataframe(pd.DataFrame(consensus_rows), width="stretch", hide_index=True)

    with right:
        st.markdown("#### What Drives the Predictions (Top 12)")
        top_imp = tree_imp.tail(12)
        fig_imp, ax_imp = plt.subplots(figsize=(6.8, 4.4))
        style_dark_axes(fig_imp, [ax_imp])
        ax_imp.barh(top_imp.index, top_imp.values, color="#58A6FF", alpha=0.88)
        ax_imp.set_xlabel("Relative Importance")
        fig_imp.tight_layout()
        st.pyplot(fig_imp)
        plt.close(fig_imp)
