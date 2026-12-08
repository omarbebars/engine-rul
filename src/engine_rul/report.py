"""Failure analysis and README plots, from the saved Week 2 models (no training).

python -m engine_rul.report
"""

import numpy as np
import pandas as pd

BUCKETS = [0, 50, 100, 150, np.inf]
BUCKET_LABELS = ["0-50", "50-100", "100-150", "150+"]


def by_true_rul(df: pd.DataFrame) -> pd.DataFrame:
    """Error and interval coverage per true-RUL bucket. df: true, pred, lower, upper."""
    err = df["pred"] - df["true"]
    inside = (df["true"] >= df["lower"]) & (df["true"] <= df["upper"])
    bucket = pd.cut(df["true"], BUCKETS, right=False, labels=BUCKET_LABELS)
    g = pd.DataFrame({"bucket": bucket, "err": err, "inside": inside}).groupby(
        "bucket", observed=True)
    return pd.DataFrame({
        "engines": g.size(),
        "rmse": g["err"].apply(lambda e: float(np.sqrt((e ** 2).mean()))),
        "mean_error": g["err"].mean(),  # above 0: predicts too much life left (the risky side)
        "coverage": g["inside"].mean(),
    }).reset_index()


# ---- report: python -m engine_rul.report -------------------------------------------------------

BLUE, BLUE_LIGHT, GRAY, INK, INK2 = "#257de0", "#cfe2f8", "#b8b8b8", "#191919", "#666666"
NAMES = {"mean": "Mean guess", "linear": "Linear", "ridge": "Ridge",
         "random_forest": "Random forest", "xgboost": "XGBoost", "lstm": "LSTM"}
CHOSEN = "xgboost"  # best in cross-validation; the test set did not choose it


def _style(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRAY)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(color="#eeeeee", linewidth=0.8)
    ax.set_axisbelow(True)


def test_predictions(subset: str, model: str = CHOSEN):
    """(last-cycle table with true/pred/lower/upper, per-row predictions, raw test, bundle)."""
    from engine_rul import ROOT
    from engine_rul.data import load
    from engine_rul.final import load_bundle, predict_rows

    bundle = load_bundle(ROOT / "models" / f"{subset}_{model}.joblib")
    _, test, true_rul = load(subset)
    rows = predict_rows(bundle, test)
    last = rows.groupby("unit").tail(1).reset_index(drop=True)
    m = bundle["margin"]
    last = last.assign(subset=subset, true=true_rul, lower=(last["pred"] - m).clip(lower=0),
                       upper=last["pred"] + m)
    return last, rows, test, bundle


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from engine_rul import ROOT
    from engine_rul.data import RUL_CAP, SUBSETS, load
    from engine_rul.evaluate import rmse

    if not any((ROOT / "models").glob(f"*_{CHOSEN}.joblib")):
        raise SystemExit("No saved models in models/. Run colab.ipynb (steps 6 and 7) first.")
    img, res = ROOT / "docs" / "img", ROOT / "results"
    img.mkdir(parents=True, exist_ok=True)
    scores = pd.read_csv(res / "test_scores.csv")
    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK2})

    lasts, failure, worst, per_row = [], [], [], {}
    for s in SUBSETS:
        last, rows, test, bundle = test_predictions(s)
        saved = scores.query("subset == @s and model == @CHOSEN")["test_rmse"].item()
        assert abs(rmse(last["true"], last["pred"]) - saved) < 0.01, f"{s}: differs from Week 2"
        lasts.append(last)
        per_row[s] = (rows, test, bundle)
        failure.append(by_true_rul(last).assign(subset=s))
        last = last.assign(error=last["pred"] - last["true"], cycles_seen=last["cycle"])
        worst.append(last.reindex(last["error"].abs().sort_values(ascending=False).index)
                     .head(5)[["subset", "unit", "cycles_seen", "true", "pred", "error"]])
    pd.concat(failure)[["subset", "bucket", "engines", "rmse", "mean_error", "coverage"]].round(
        2).to_csv(res / "failure_analysis.csv", index=False)
    pd.concat(worst).round(1).to_csv(res / "worst_engines.csv", index=False)

    # 1. Model comparison on the official test set
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.2), sharex=True)
    for ax, s in zip(axes, SUBSETS, strict=True):
        d = scores[scores["subset"] == s].set_index("model").loc[list(NAMES)]
        colors = [BLUE if m == CHOSEN else GRAY for m in d.index]
        ax.barh([NAMES[m] for m in d.index], d["test_rmse"], color=colors, height=0.65)
        for y, v in enumerate(d["test_rmse"]):
            ax.text(v + 1, y, f"{v:.1f}", va="center", fontsize=8.5, color=INK)
        ax.invert_yaxis()
        ax.set_title(s, fontsize=10, color=INK)
        _style(ax)
        ax.grid(axis="y", visible=False)
        if s != SUBSETS[0]:
            ax.tick_params(labelleft=False)
    axes[0].set_xlim(0, 68)
    fig.supxlabel("RMSE on NASA's official test set (cycles, lower is better)", fontsize=9,
                  color=INK2)
    fig.tight_layout()
    fig.savefig(img / "model_comparison.png", dpi=150)

    # 2. Predicted vs true remaining life, chosen model
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.3), sharex=True, sharey=True)
    for ax, last in zip(axes, lasts, strict=True):
        ax.plot([0, 200], [0, 200], color=GRAY, linewidth=1, linestyle="--")
        ax.axhline(RUL_CAP, color=GRAY, linewidth=1)
        ax.scatter(last["true"], last["pred"], s=14, color=BLUE, edgecolor="white",
                   linewidth=0.5)
        ax.set_title(last["subset"].iloc[0], fontsize=10)
        _style(ax)
    axes[2].text(198, RUL_CAP + 5, "training cap 125", ha="right", fontsize=8, color=INK2)
    axes[2].text(196, 182, "perfect", ha="right", fontsize=8, color=INK2)
    axes[0].set_ylabel("Predicted RUL (cycles)")
    fig.supxlabel("True remaining useful life at the last observed cycle (cycles)", fontsize=9,
                  color=INK2)
    fig.tight_layout()
    fig.savefig(img / "pred_vs_true.png", dpi=150)

    # 3. Error against true RUL (failure analysis)
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.3), sharex=True, sharey=True)
    for ax, last in zip(axes, lasts, strict=True):
        ax.axhline(0, color=GRAY, linewidth=1)
        ax.axvline(RUL_CAP, color=GRAY, linewidth=1, linestyle="--")
        ax.scatter(last["true"], last["pred"] - last["true"], s=14, color=BLUE,
                   edgecolor="white", linewidth=0.5)
        ax.set_title(last["subset"].iloc[0], fontsize=10)
        _style(ax)
    axes[0].text(3, 52, "too late (risky)", fontsize=8, color=INK2)
    axes[0].text(3, -78, "too early (safe side)", fontsize=8, color=INK2)
    axes[0].set_ylabel("Predicted minus true (cycles)")
    fig.supxlabel("True remaining useful life (cycles); dashed line: training cap 125",
                  fontsize=9, color=INK2)
    fig.tight_layout()
    fig.savefig(img / "error_vs_true.png", dpi=150)

    # 4. One test engine over time, with its 90% interval
    rows, test, bundle = per_row["FD001"]
    last = lasts[0]
    unit = int(last.loc[last["cycle"].idxmax(), "unit"])  # longest history
    e = rows[rows["unit"] == unit]
    true_last = last.loc[last["unit"] == unit, "true"].item()
    true = true_last + e["cycle"].max() - e["cycle"]
    m = bundle["margin"]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.fill_between(e["cycle"], (e["pred"] - m).clip(lower=0), e["pred"] + m, color=BLUE_LIGHT,
                    linewidth=0)
    ax.plot(e["cycle"], true, color=INK2, linewidth=2, linestyle="--")
    ax.plot(e["cycle"], e["pred"], color=BLUE, linewidth=2)
    x_end = e["cycle"].max()
    ax.text(x_end + 3, e["pred"].iloc[-1], "predicted", color=INK, va="center", fontsize=9)
    ax.text(60, true.iloc[60] + 14, "true remaining life", color=INK, fontsize=9)
    ax.text(e["cycle"].iloc[5], e["pred"].iloc[5] + m - 6, "90% interval", color=INK2,
            fontsize=8.5)
    ax.set_xlim(0, x_end + 25)
    ax.set_xlabel("Cycle (flight)")
    ax.set_ylabel("Remaining useful life (cycles)")
    ax.set_title(f"FD001 test engine {unit}: XGBoost prediction at every cycle", fontsize=10)
    _style(ax)
    fig.tight_layout()
    fig.savefig(img / "engine_example.png", dpi=150)

    # 5. Why per-condition normalisation matters (FD002, one training engine)
    train = load("FD002")[0]
    eng = train[train["unit"] == 1]
    norm = per_row["FD002"][2]["normaliser"]
    z = norm.transform(eng)
    fig, axes = plt.subplots(2, 1, figsize=(8, 4.6), sharex=True)
    axes[0].scatter(eng["cycle"], eng["x11"], s=6, color=GRAY)
    axes[0].set_title("FD002 engine 1, sensor 11: raw values jump between 6 flight conditions",
                      fontsize=10)
    axes[1].scatter(z["cycle"], z["x11"], s=6, color=BLUE)
    axes[1].plot(z["cycle"], z["x11"].rolling(15, min_periods=1).mean(), color=INK,
                 linewidth=1.5)
    axes[1].set_title("After per-condition normalisation: the wear trend shows", fontsize=10)
    axes[1].set_xlabel("Cycle (flight)")
    axes[0].set_ylabel("Raw value")
    axes[1].set_ylabel("Standardised")
    for ax in axes:
        _style(ax)
    fig.tight_layout()
    fig.savefig(img / "conditions.png", dpi=150)
    print("wrote", ", ".join(p.name for p in sorted(img.glob("*.png"))))
    print(pd.read_csv(res / "failure_analysis.csv").to_string(index=False))
    print(pd.read_csv(res / "worst_engines.csv").to_string(index=False))


if __name__ == "__main__":
    main()
