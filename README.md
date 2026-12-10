# Engine RUL: remaining useful life of turbofan engines

Predicts how many flight cycles a turbofan engine has left before failure, from its sensor
history. Data: NASA's C-MAPSS simulated engines, all four subsets. The focus is on doing the
basics properly: no leakage between engines, a validation set-up that predicts the real test
score, one look at the official test set, and prediction intervals whose coverage is measured.

Simulated data. Not for real maintenance decisions.

## In plain words

**The problem.** Jet engines wear out slowly. Airlines want to know when an engine needs
maintenance: too early wastes money, too late is dangerous. Each engine has sensors
(temperatures, pressures, speeds) that are recorded on every flight.

**What this project does.** It reads an engine's sensor history and estimates how many more
flights it can make before it fails. Think of a car that tells you "about 40 trips left before
the brakes need changing", based on how the brakes have behaved so far.

**How good is it.** On 100 test engines it has never seen, the estimate is off by about 10
flights on average. When an engine is close to failure (under 50 flights left), it is off by
only 4 to 8 flights, which is when it matters most. Every estimate also comes with a range,
for example "between 20 and 60 flights", and the true answer falls inside that range about
9 times out of 10 (8 out of 10 on the hardest subset, FD003).

**Where it is weak.** For brand new engines it can only say "more than about 125 flights",
because early on the sensors show no wear yet. This is explained, measured and shown in
plots below.

**What makes it trustworthy.** The model was never tuned by looking at the final test
engines. A separate check, built to mimic the test, predicted the final score within about
one flight before the test was run.

Words used below: a *cycle* is one flight. *RUL* (remaining useful life) is the number of
flights left. *RMSE* and *MAE* are average errors in flights; lower is better.

## Results

XGBoost, chosen by cross-validation, scored once on NASA's official test set (last observed
cycle of every test engine):

| Subset | Conditions / fault types | Test engines | RMSE | MAE | NASA score | 90% interval | Coverage |
|---|---|---|---|---|---|---|---|
| FD001 | 1 / 1 | 100 | 13.9 | 10.2 | 272 | ± 24 | 88% |
| FD002 | 6 / 1 | 259 | 25.4 | 16.9 | 7,012 | ± 41 | 89% |
| FD003 | 1 / 2 | 100 | 14.3 | 10.3 | 372 | ± 19 | 82% |
| FD004 | 6 / 2 | 248 | 26.0 | 18.0 | 4,588 | ± 51 | 90% |

RMSE and MAE are in cycles. The NASA score (Saxena et al., 2008) is a sum over test engines that
punishes late predictions more than early ones. Coverage is the share of test engines whose true
remaining life fell inside the 90% interval.

![Test RMSE of all six models per subset](docs/img/model_comparison.png)

**The validation predicted the test score.** Cross-validation scores random cut points of
held-out engines, the way the test set is built. It landed within about one cycle of the real
test result:

| XGBoost RMSE | FD001 | FD002 | FD003 | FD004 |
|---|---|---|---|---|
| Cross-validation (test-like cut points) | 15.0 | 25.5 | 13.7 | 27.2 |
| Official test set | 13.9 | 25.4 | 14.3 | 26.0 |

Random forest scored slightly better than XGBoost on the FD001 test set (13.5 vs 13.9). XGBoost
stays the chosen model: it was picked by cross-validation before the test set was opened.

## Where the model fails

![Prediction error against true remaining life](docs/img/error_vs_true.png)

**Engines far from failure (FD002, FD004).** The training target is capped at 125 cycles (early
in life the sensors show no wear, so the exact number cannot be read from them). The model
therefore never predicts much above 125. In FD002 and FD004, 14% and 17% of test engines have
more than 150 cycles left, and all of them are under-predicted by 50 cycles on average. Without
those engines the RMSE is 14.7 (FD002) and 16.0 (FD004), close to the single-condition subsets.
The error is on the safe side: the model says the engine has less life left than it has.

**Engines close to failure are predicted well.** With fewer than 50 cycles left, RMSE is 4 to 8
cycles on every subset (`results/failure_analysis.csv`).

**FD003 intervals are too narrow (82% instead of 90%).** FD003 has two fault types. For engines
with 100 to 150 cycles left, only 64% of true values fell inside the interval. Three of its five
worst engines are predicted too late (`results/worst_engines.csv`), for example engine 16:
predicted 101 cycles, true 56. The interval width is calibrated on 20 held-out training engines,
which is few for two fault types. This is reported as measured, not tuned away.

![Predicted against true remaining life](docs/img/pred_vs_true.png)

One test engine, predicted at every cycle. Early on, the prediction sits near the cap while the
true remaining life is far higher; it follows the truth once wear shows in the sensors:

![One FD001 test engine over time](docs/img/engine_example.png)

## How it works

1. **Labels.** Remaining life = last cycle of the engine minus current cycle, capped at 125.
2. **Flight conditions.** FD002 and FD004 mix six operating conditions, and raw sensor levels
   jump between them. KMeans on the three operational settings finds the condition; each sensor
   is standardised per condition, with statistics from training engines only. Sensors that never
   vary are dropped.

   ![Sensor 11 before and after per-condition normalisation](docs/img/conditions.png)

3. **Features.** For each sensor over the last 30 cycles: current value, mean, standard
   deviation and slope. Only past cycles are used, because test engines are cut off.
4. **Models.** Mean guess, linear regression (current values only), ridge, random forest,
   XGBoost, and an LSTM (PyTorch, 2 layers, sequences of 30 cycles, early stopping). One model
   per subset.
5. **Validation.** 5-fold GroupKFold by engine, so no engine is on both sides. Normalisation and
   features are refit inside each fold. The test-like score uses 10 random cut points per
   validation engine, limited to the range of remaining life the official test set contains. A
   first version allowed cut points with 200 to 400 cycles left, which the test set never has;
   it reported 36 instead of 15 on FD001 and was fixed.
6. **Intervals.** Split conformal prediction: 20% of training engines are held out, the 90th
   percentile of absolute error on their test-like cut points is the interval half-width. The
   final models train on the other 80%.
7. **Test set.** Scored once per final model. Nothing was chosen by test score.

Experiments are logged with MLflow (local).

## Run it

Training runs on Google Colab (GPU for the LSTM, about 45 to 60 minutes): open `colab.ipynb` and
follow `docs/colab.md`. The last step downloads a zip with the results and the trained models;
unzip it into the project folder.

On a laptop (Python 3.12+), no training:

```bash
pip install -e .[dev]
pytest                          # synthetic-data tests: labels, leakage, features, intervals
python -m engine_rul.report     # plots and failure tables from the saved models
streamlit run app.py            # demo: pick a test engine, see prediction and interval
```

Training commands, if you have the memory: `python -m engine_rul.run_all` (cross-validation)
and `python -m engine_rul.final` (final models and test scores). Install `.[lstm]` for the LSTM.

```
src/engine_rul/
  data.py         read subsets, add capped and uncapped RUL labels
  conditions.py   per-condition normalisation (KMeans on operational settings)
  features.py     30-cycle window features
  models.py       model ladder, GroupKFold cross-validation, test-like cut points
  lstm.py         LSTM with the same fit/predict interface
  conformal.py    split conformal margin and coverage
  final.py        final models, test scoring, loading saved models
  report.py       plots and failure analysis
app.py            Streamlit demo
colab.ipynb       training on Colab, every step checks its own output
```

## Limitations

- Simulated engines. Real fleet data is noisier and has maintenance events.
- The cap at 125 cycles means the model cannot tell an engine with 150 cycles left from one
  with 300. Fine for maintenance planning near failure, wrong for long-range forecasts.
- One interval width per subset. A width that grows with the difficulty of each engine
  (normalised conformal prediction) would fit FD003 better.
- Cut points from the same calibration engine are correlated, so the 90% guarantee is only
  approximate.
- The LSTM is small and untuned. Deep models in the literature report lower RMSE on FD002 and
  FD004; matching them was not the goal.

## Data

A. Saxena and K. Goebel (2008). Turbofan Engine Degradation Simulation Data Set. NASA Prognostics
Data Repository, NASA Ames Research Center. Public domain; the original zip is included in
`data/raw/` with its SHA-256 checked before use.

## License

MIT, see `LICENSE`. The NASA data is public domain.
