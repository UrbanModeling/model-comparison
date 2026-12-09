"""Run feature-scale ablation experiments for the temporal test split.

The four configurations reproduce the sensitivity analysis reported in Fig. S7
and Table S3 of the supplementary material.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = REPO_ROOT / "data" / "processed"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "data" / "ablation"
TARGET_COL = "co2"
RANDOM_SEED = 0

IDENTIFIER_VARS = ["uid", "prov_id", "year"]
COUNTY_VARS = [
    "dew", "temp", "pop", "gdp", "area_crop", "area_forest", "area_urban",
    "pm25", "evap", "wind", "press", "solar", "precip",
]
PROV_SOCIO_VARS = [
    "val_ind", "export", "import", "val_pri", "val_sec", "val_ter",
    "inc_urban", "inc_rural", "pass_vol", "cars",
]
PROV_ENERGY_VARS = [
    "coal_raw", "coal_clean", "briquettes", "coke", "gas_coke", "oil_crude",
    "gasoline", "kerosene", "diesel", "oil_fuel", "lpg", "gas_ref",
    "gas_nat", "heat", "elec",
]
PROV_VARS = PROV_SOCIO_VARS + PROV_ENERGY_VARS

FEATURE_SETS = {
    "full": IDENTIFIER_VARS + COUNTY_VARS + PROV_VARS,
    "no_id": COUNTY_VARS + PROV_VARS,
    "no_prov": IDENTIFIER_VARS + COUNTY_VARS,
    "county_only": COUNTY_VARS,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["all", "xgb", "lgb", "catboost"], default="all")
    parser.add_argument("--grid", choices=["quick", "full"], default="quick")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--target", default=TARGET_COL)
    return parser.parse_args()


def parameter_values(mode: str) -> tuple[list[int], list[float]]:
    if mode == "full":
        return [100, 200, 300, 500, 1000], [0.01, 0.05, 0.1, 0.2, 0.3]
    return [200, 500], [0.05, 0.1, 0.2]


def build_model(name: str, grid_mode: str):
    estimators, rates = parameter_values(grid_mode)
    if name == "xgb":
        import xgboost as xgb

        estimator = xgb.XGBRegressor(
            objective="reg:squarederror", random_state=RANDOM_SEED, n_jobs=-1
        )
        grid = {"reg__n_estimators": estimators, "reg__learning_rate": rates}
    elif name == "lgb":
        import lightgbm as lgb

        estimator = lgb.LGBMRegressor(random_state=RANDOM_SEED, n_jobs=1, verbosity=-1)
        grid = {"reg__n_estimators": estimators, "reg__learning_rate": rates}
    else:
        from catboost import CatBoostRegressor

        estimator = CatBoostRegressor(
            random_state=RANDOM_SEED,
            verbose=0,
            thread_count=1,
            allow_writing_files=False,
        )
        grid = {"reg__iterations": estimators, "reg__learning_rate": rates}
    return estimator, grid


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float | int]:
    mse = mean_squared_error(y_true, y_pred)
    error = y_pred - y_true
    nonzero = y_true != 0
    pe = 100.0 * error[nonzero] / y_true[nonzero]
    return {
        "mse": float(mse),
        "rmse": float(np.sqrt(mse)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "mean_pe": float(np.mean(pe)),
        "median_pe": float(np.median(pe)),
        "mean_signed_err": float(np.mean(error)),
        "median_signed_err": float(np.median(error)),
        "n_zero_true_excluded": int((~nonzero).sum()),
    }


def validate_columns(frame: pd.DataFrame, target: str) -> None:
    required = {target, *(feature for features in FEATURE_SETS.values() for feature in features)}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")


def run_model(
    model_name: str,
    train: pd.DataFrame,
    test: pd.DataFrame,
    target: str,
    grid_mode: str,
    folds: int,
    output_dir: Path,
) -> None:
    estimator, param_grid = build_model(model_name, grid_mode)
    results = []
    for feature_set, features in FEATURE_SETS.items():
        pipeline = Pipeline([("scale", StandardScaler()), ("reg", estimator)])
        cv = KFold(n_splits=folds, shuffle=True, random_state=RANDOM_SEED)
        search = GridSearchCV(
            pipeline,
            param_grid,
            cv=cv,
            scoring="neg_mean_squared_error",
            n_jobs=-1,
            verbose=1,
        )
        started = time.time()
        search.fit(train[features], train[target])
        fit_time = time.time() - started
        prediction = search.best_estimator_.predict(test[features])
        metrics = compute_metrics(test[target].to_numpy(), prediction)
        metrics.update(
            feature_set=feature_set,
            n_features=len(features),
            cv_mse=float(-search.best_score_),
            fit_time_s=fit_time,
            best_params=str(search.best_params_),
        )
        results.append(metrics)

        importance = pd.Series(
            search.best_estimator_.named_steps["reg"].feature_importances_, index=features
        ).sort_values(ascending=False)
        importance.to_csv(output_dir / f"{model_name}_{feature_set}_feature_importance.csv")
        print(
            f"[{model_name}/{feature_set}] n={len(features)} "
            f"R2={metrics['r2']:.4f} median_PE={metrics['median_pe']:.1f}%"
        )

    columns = [
        "feature_set", "n_features", "mse", "rmse", "mae", "r2", "mean_pe",
        "median_pe", "mean_signed_err", "median_signed_err",
        "n_zero_true_excluded", "cv_mse", "fit_time_s", "best_params",
    ]
    pd.DataFrame(results)[columns].to_csv(
        output_dir / f"{model_name}_ablation_summary.csv", index=False, encoding="utf-8-sig"
    )


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    train_path = args.data_dir / "merged_t_train.csv"
    test_path = args.data_dir / "merged_t_test.csv"
    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(
            f"{train_path} not found. Run `python preprocess.py` first."
        )
    train = pd.read_csv(train_path, encoding="utf-8-sig")
    test = pd.read_csv(test_path, encoding="utf-8-sig")
    validate_columns(train, args.target)
    validate_columns(test, args.target)

    models = ["xgb", "lgb", "catboost"] if args.model == "all" else [args.model]
    for model_name in models:
        run_model(
            model_name, train, test, args.target, args.grid, args.folds, args.output_dir
        )


if __name__ == "__main__":
    main()
