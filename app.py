"""Demo: pick a subset and a test engine, see its sensors and the predicted remaining life.

streamlit run app.py   (needs models/ from colab.ipynb, steps 6 and 7; no training here)
"""

import pandas as pd
import streamlit as st

from engine_rul import ROOT
from engine_rul.data import SUBSETS, load
from engine_rul.final import load_bundle, predict_rows

MODEL = "xgboost"  # best in cross-validation
ABOUT = {"FD001": "1 flight condition, 1 fault type",
         "FD002": "6 flight conditions, 1 fault type",
         "FD003": "1 flight condition, 2 fault types",
         "FD004": "6 flight conditions, 2 fault types"}

st.set_page_config(page_title="Engine RUL demo", layout="wide")
st.title("Turbofan engine: remaining useful life")
st.caption("NASA C-MAPSS simulated engines. A portfolio project, not for real maintenance "
           "decisions.")

if not (ROOT / "models" / f"FD001_{MODEL}.joblib").exists():
    st.error("No saved models in models/. Run colab.ipynb (steps 6 and 7) and unzip the "
             "downloaded file into the project folder.")
    st.stop()


@st.cache_resource
def bundle(subset: str) -> dict:
    return load_bundle(ROOT / "models" / f"{subset}_{MODEL}.joblib")


@st.cache_data
def test_data(subset: str):
    _, test, true_rul = load(subset)
    return test, true_rul


c1, c2 = st.columns(2)
subset = c1.selectbox("Subset", SUBSETS, format_func=lambda s: f"{s} ({ABOUT[s]})")
test, true_rul = test_data(subset)
units = sorted(test["unit"].unique())
unit = c2.selectbox(f"Test engine (1 to {len(units)})", units)

b = bundle(subset)
engine = test[test["unit"] == unit]
rows = predict_rows(b, engine).set_index("cycle")
pred, m = rows["pred"].iloc[-1], b["margin"]
true = float(true_rul[units.index(unit)])

k1, k2, k3 = st.columns(3)
k1.metric("Predicted remaining life", f"{pred:.0f} cycles")
k2.metric("90% interval", f"{max(pred - m, 0):.0f} to {pred + m:.0f} cycles")
k3.metric("True remaining life (NASA answer file)", f"{true:.0f} cycles",
          delta=f"prediction error {pred - true:+.0f}", delta_color="off")

st.subheader(f"Prediction at every cycle seen so far ({len(rows)} cycles)")
true_line = true + rows.index.max() - rows.index
st.line_chart(pd.DataFrame({"predicted": rows["pred"], "true": true_line}, index=rows.index),
              x_label="cycle (flight)", y_label="remaining life (cycles)")

st.subheader("Sensors, normalised per flight condition")
norm = b["normaliser"]
z = norm.transform(engine).set_index("cycle")
picked = st.multiselect("Sensors", norm.sensors, default=[s for s in ("x2", "x4", "x11", "x15")
                                                          if s in norm.sensors])
if picked:
    st.line_chart(z[picked].rolling(5, min_periods=1).mean(), x_label="cycle (flight)",
                  y_label="standard deviations from normal")

scores = pd.read_csv(ROOT / "results" / "test_scores.csv").query(
    "subset == @subset and model == @MODEL").iloc[0]
st.caption(f"Model: XGBoost on 30-cycle window features, chosen by 5-fold cross-validation. "
           f"On {subset}'s official test set: RMSE {scores['test_rmse']:.1f} cycles; the 90% "
           f"interval (split conformal) contained the true value for "
           f"{scores['coverage']:.0%} of engines. Sensor lines are smoothed over 5 cycles.")
