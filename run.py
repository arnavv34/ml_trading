import sys
import time
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from core import (
    FEATURES,
    FEATURE_LABELS,
    load_data,
    synthetic,
    make_features,
    to_xy,
    evaluate_all,
    walk_forward_all,
)

HORIZON = 5
THRESHOLD = 0.55

t0 = time.perf_counter()
ticker = sys.argv[1] if len(sys.argv) > 1 else "^NSEI"
csv = sys.argv[2] if len(sys.argv) > 2 else None
df = synthetic() if ticker == "SYNTHETIC" else load_data(ticker, csv=csv)
x = make_features(df, horizon=HORIZON)
print(f"{ticker}: {len(x)} rows, {x.index[0].date()} to {x.index[-1].date()} (Horizon: {HORIZON}d)")

rows, curves, bh, _, fitted_map, _, te = evaluate_all(x, horizon=HORIZON, threshold=THRESHOLD)
wf_map = walk_forward_all(x, horizon=HORIZON)
for res in rows:
    wf = wf_map[res["model"]]
    res["wf_acc_mean"] = sum(wf) / len(wf)

res_df = pd.DataFrame(rows).set_index("model")
pd.set_option("display.width", 220)
print(res_df.round(4))
res_df.round(4).to_csv("results.csv")

plt.figure(figsize=(10, 5))
for n, e in curves.items():
    plt.plot(e, label=n)
plt.plot(bh, label="Buy & Hold", color="black", linestyle="--")
plt.title(f"Out-of-Sample Equity Curve ({ticker}, {HORIZON}-Day Horizon)")
plt.ylabel("Growth of ₹1")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("equity_curve.png", dpi=150)
plt.close("all")

et = fitted_map["Extra Trees"]
imp = pd.Series(et.feature_importances_, index=[FEATURE_LABELS[f] for f in FEATURES]).sort_values()
plt.figure(figsize=(8, 6))
imp.plot.barh()
plt.title("Top Market Factors (Extra Trees)")
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=150)
plt.close("all")

sample = te.iloc[[0, len(te) // 2, -1]]
X_sample, _ = to_xy(sample)
probs = et.predict_proba(X_sample)[:, 1]
out = pd.DataFrame({
    "Date": sample.index.date,
    "Expected Trend": sample["target"].map({1: "UP", 0: "DOWN"}).values,
    "Predicted Trend": ["UP" if p >= 0.5 else "DOWN" for p in probs],
    "Confidence": [f"{max(p, 1 - p):.1%}" for p in probs],
})
print(out)
out.to_csv("test_cases.csv", index=False)
print(f"Completed in {time.perf_counter() - t0:.2f}s")
