"""Cross-validate every model on every subset, log to MLflow, write results/cv_week1.csv.

python -m engine_rul.run_all [--subsets FD001 FD002] [--models xgboost]
The official test set is not touched here (scored once per final model, Week 2).
"""

import argparse
import time

import mlflow
import pandas as pd

from engine_rul import ROOT
from engine_rul.data import RUL_CAP, SUBSETS, add_rul, load
from engine_rul.features import WINDOW
from engine_rul.models import MODELS, N_FOLDS, cross_validate


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subsets", nargs="+", default=list(SUBSETS))
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    args = ap.parse_args()

    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
    mlflow.set_experiment("engine-rul-cv")
    rows = []
    for subset in args.subsets:
        train = add_rul(load(subset)[0])
        for name in args.models:
            t0 = time.time()
            with mlflow.start_run(run_name=f"{subset}-{name}"):
                mlflow.log_params({"subset": subset, "model": name, "rul_cap": RUL_CAP,
                                   "window": WINDOW, "folds": N_FOLDS})
                scores = cross_validate(subset, name, train)
                mlflow.log_metrics(scores)
            rows.append({"subset": subset, "model": name, **scores,
                         "seconds": round(time.time() - t0, 1)})
            print(f"{subset} {name:14s} RMSE {scores['cv_rmse_mean']:6.2f} "
                  f"± {scores['cv_rmse_std']:.2f} | test-like RMSE "
                  f"{scores['cv_cut_rmse_mean']:6.2f}  ({rows[-1]['seconds']}s)", flush=True)
    out = ROOT / "results" / "cv_week1.csv"
    out.parent.mkdir(exist_ok=True)
    pd.DataFrame(rows).round(3).to_csv(out, index=False)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
