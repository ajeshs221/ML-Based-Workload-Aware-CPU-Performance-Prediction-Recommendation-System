from pathlib import Path

import numpy as np
import pandas as pd
import joblib

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder
)
from sklearn.linear_model import (
    LinearRegression,
    Ridge
)
from sklearn.model_selection import GroupKFold
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    mean_absolute_percentage_error
)
root = Path(__file__).resolve().parents[1]
processed = root / "data" / "processed"
models = root / "models"
results_dir = root / "results"
models.mkdir(parents=True, exist_ok=True)
results_dir.mkdir(parents=True, exist_ok=True)
train = pd.read_csv(
    processed / "ml_train_features.csv"
)

print("TRAINING DATA")
print("Training rows:", len(train))
print("Training CPUs:", train["cpu_key"].nunique())
print("Benchmark suites:", train["suite"].nunique())
numeric_features = [
    "cores",
    "threads",
    "base_clock_ghz",
    "boost_clock_ghz",
    "reported_tdp_w"
]

categorical_features = [
    "manufacturer",
    "suite"
]

features = numeric_features + categorical_features

target = "ml_target"

required = features + [target, "cpu_key"]

missing = set(required) - set(train.columns)

if missing:
    raise ValueError(
        f"Missing columns: {missing}"
    )

if train[["cpu_key", "suite", target]].isna().any().any():
    raise ValueError(
        "Missing CPU identifiers, suites or targets."
    )

if not np.isfinite(train[target]).all():
    raise ValueError("Invalid target values.")

X = train[features].copy()

y = train[target].to_numpy()

groups = train["cpu_key"].to_numpy()

numeric_transformer = Pipeline([
    (
        "imputer",
        SimpleImputer(strategy="median")
    ),
    (
        "scaler",
        StandardScaler()
    )
])

categorical_transformer = Pipeline([
    (
        "imputer",
        SimpleImputer(strategy="most_frequent")
    ),
    (
        "encoder",
        OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        )
    )
])

preprocessor = ColumnTransformer([
    (
        "numeric",
        numeric_transformer,
        numeric_features
    ),
    (
        "categorical",
        categorical_transformer,
        categorical_features
    )
])
candidates = {
    "Linear Regression": LinearRegression(),

    "Ridge alpha=0.01": Ridge(alpha=0.01),

    "Ridge alpha=0.1": Ridge(alpha=0.1),

    "Ridge alpha=1.0": Ridge(alpha=1.0),

    "Ridge alpha=10.0": Ridge(alpha=10.0),

    "Ridge alpha=100.0": Ridge(alpha=100.0)
}

cv = GroupKFold(n_splits=5)

splits = list(
    cv.split(X, y, groups=groups)
)

print("CROSS-VALIDATION FOLDS")

for fold, (tr_idx, val_idx) in enumerate(
    splits,
    start=1
):

    train_groups = set(groups[tr_idx])
    val_groups = set(groups[val_idx])

    if train_groups & val_groups:
        raise ValueError(
            f"CPU leakage in fold {fold}"
        )

    missing_suites = (
        set(X.iloc[val_idx]["suite"])
        - set(X.iloc[tr_idx]["suite"])
    )

    if missing_suites:
        raise ValueError(
            f"Fold {fold}: "
            f"Missing training suites {missing_suites}"
        )

    print(
        f"Fold {fold} | "
        f"Train CPUs: {len(train_groups)} | "
        f"Validation CPUs: {len(val_groups)} | "
        f"Train rows: {len(tr_idx)} | "
        f"Validation rows: {len(val_idx)}"
    )

metadata = pd.read_csv(
    processed / "benchmark_metadata_final.csv"
)

direction_map = metadata.set_index(
    "suite"
)["direction"].to_dict()

directions = train["suite"].map(direction_map)

if not directions.isin(["HIGHER", "LOWER"]).all():
    raise ValueError("Invalid benchmark directions.")

signs = np.where(
    directions == "HIGHER",
    1.0,
    -1.0
)

actual_performance = np.exp(y * signs)

def calculate_metrics(
    actual_target,
    predicted_target,
    actual_raw,
    predicted_raw,
    suites
):

    mae = mean_absolute_error(
        actual_target,
        predicted_target
    )

    rmse = np.sqrt(
        mean_squared_error(
            actual_target,
            predicted_target
        )
    )

    mape = mean_absolute_percentage_error(
        actual_raw,
        predicted_raw
    ) * 100

    errors = pd.DataFrame({
        "suite": suites,
        "ape": (
            np.abs(actual_raw - predicted_raw)
            / actual_raw
        ) * 100
    })

    macro_mape = (
        errors.groupby("suite")["ape"]
        .mean()
        .mean()
    )

    return {
        "MAE_log": mae,
        "RMSE_log": rmse,
        "MAPE_percent": mape,
        "Macro_MAPE_percent": macro_mape
    }
baseline_oof = np.full(len(train), np.nan)

for tr_idx, val_idx in splits:

    fold_train = train.iloc[tr_idx]

    medians = (
        fold_train.groupby("suite")[target]
        .median()
    )

    baseline_oof[val_idx] = (
        X.iloc[val_idx]["suite"]
        .map(medians)
        .to_numpy()
    )

if not np.isfinite(baseline_oof).all():
    raise ValueError("Invalid baseline predictions.")

baseline_raw = np.exp(
    baseline_oof * signs
)

baseline_metrics = calculate_metrics(
    y,
    baseline_oof,
    actual_performance,
    baseline_raw,
    train["suite"].to_numpy()
)

results = [{
    "model": "Median Baseline",
    **baseline_metrics
}]

print("CV BASELINE")

print(
    f"MAPE: "
    f"{baseline_metrics['MAPE_percent']:.2f}%"
)

print(
    f"MAE (log): "
    f"{baseline_metrics['MAE_log']:.4f}"
)

fold_results = []
all_predictions = []

print("MODEL CROSS-VALIDATION")

for model_name, estimator in candidates.items():

    oof_predictions = np.full(
        len(train),
        np.nan
    )

    for fold, (tr_idx, val_idx) in enumerate(
        splits,
        start=1
    ):

        X_tr = X.iloc[tr_idx]
        X_val = X.iloc[val_idx]

        y_tr = y[tr_idx]
        y_val = y[val_idx]

        suite_medians = (
            train.iloc[tr_idx]
            .groupby("suite")[target]
            .median()
        )

        train_offsets = (
            X_tr["suite"]
            .map(suite_medians)
            .to_numpy()
        )

        val_offsets = (
            X_val["suite"]
            .map(suite_medians)
            .to_numpy()
        )
        y_tr_centered = y_tr - train_offsets
        pipeline = Pipeline([
            (
                "preprocessor",
                clone(preprocessor)
            ),
            (
                "regressor",
                clone(estimator)
            )
        ])

        pipeline.fit(
            X_tr,
            y_tr_centered
        )

        predicted_centered = pipeline.predict(
            X_val
        )

        predicted_target = (
            predicted_centered + val_offsets
        )

        oof_predictions[val_idx] = (
            predicted_target
        )

        predicted_raw = np.exp(
            predicted_target * signs[val_idx]
        )

        fold_metrics = calculate_metrics(
            y_val,
            predicted_target,
            actual_performance[val_idx],
            predicted_raw,
            X_val["suite"].to_numpy()
        )

        fold_results.append({
            "model": model_name,
            "fold": fold,
            "validation_cpus": len(
                set(groups[val_idx])
            ),
            "validation_records": len(val_idx),
            **fold_metrics
        })

    if not np.isfinite(oof_predictions).all():
        raise ValueError(
            f"Invalid predictions: {model_name}"
        )

    predicted_raw = np.exp(
        oof_predictions * signs
    )

    model_metrics = calculate_metrics(
        y,
        oof_predictions,
        actual_performance,
        predicted_raw,
        train["suite"].to_numpy()
    )

    results.append({
        "model": model_name,
        **model_metrics
    })

    prediction_df = pd.DataFrame({
        "model": model_name,
        "cpu_key": train["cpu_key"],
        "suite": train["suite"],
        "actual_target": y,
        "predicted_target": oof_predictions,
        "actual_performance": actual_performance,
        "predicted_performance": predicted_raw
    })

    all_predictions.append(prediction_df)

    print(
        f"{model_name:22s} | "
        f"MAE: {model_metrics['MAE_log']:.4f} | "
        f"RMSE: {model_metrics['RMSE_log']:.4f} | "
        f"MAPE: {model_metrics['MAPE_percent']:.2f}%"
    )
results_df = pd.DataFrame(results)

baseline_mae = baseline_metrics["MAE_log"]

results_df["MAE_improvement_percent"] = (
    (
        baseline_mae - results_df["MAE_log"]
    ) / baseline_mae
) * 100

results_df = results_df.sort_values(
    "MAE_log"
).reset_index(drop=True)

print("MODEL COMPARISON")

print(
    results_df.round(4).to_string(index=False)
)

feature_models = results_df[
    results_df["model"] != "Median Baseline"
]

best_model_name = feature_models.iloc[0]["model"]

best_ridge_name = results_df[
    results_df["model"].str.startswith("Ridge")
].iloc[0]["model"]

print("MODEL SELECTION")

print(
    "Best feature-based model:",
    best_model_name
)

print(
    "Best Ridge configuration:",
    best_ridge_name
)

print(
    "Best overall CV model:",
    results_df.iloc[0]["model"]
)
full_suite_medians = (
    train.groupby("suite")[target]
    .median()
)

full_offsets = (
    X["suite"]
    .map(full_suite_medians)
    .to_numpy()
)

y_centered = y - full_offsets

selected_models = {
    "linear_regression": "Linear Regression",
    "ridge_regression": best_ridge_name
}

for filename, model_name in selected_models.items():

    final_pipeline = Pipeline([
        (
            "preprocessor",
            clone(preprocessor)
        ),
        (
            "regressor",
            clone(candidates[model_name])
        )
    ])

    final_pipeline.fit(
        X,
        y_centered
    )
    model_bundle = {
        "model_name": model_name,
        "pipeline": final_pipeline,
        "suite_medians": (
            full_suite_medians.to_dict()
        ),
        "direction_map": direction_map,
        "features": features,
        "target": target
    }

    model_path = (
        models / f"{filename}.joblib"
    )

    joblib.dump(
        model_bundle,
        model_path
    )

    print("Saved model:", model_path)

results_df.to_csv(
    results_dir / "linear_ridge_cv_metrics.csv",
    index=False
)

pd.DataFrame(fold_results).to_csv(
    results_dir / "linear_ridge_fold_metrics.csv",
    index=False
)

pd.concat(
    all_predictions,
    ignore_index=True
).to_csv(
    results_dir / "linear_ridge_oof_predictions.csv",
    index=False
)

print("SUCCESS")

print("Feature-based models evaluated:", len(candidates))
print("Cross-validation folds:", len(splits))
print("Training CPUs:", train["cpu_key"].nunique())
print("Held-out test data used in this step: NO")
print("\nResults saved:", results)
print("Models saved:", models)
