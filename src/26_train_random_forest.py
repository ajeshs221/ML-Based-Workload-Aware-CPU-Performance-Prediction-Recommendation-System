from pathlib import Path
from itertools import product
import numpy as np
import pandas as pd
import joblib
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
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

metadata = pd.read_csv(
    processed / "benchmark_metadata_final.csv"
)

previous_metrics = pd.read_csv(
    results_dir / "linear_ridge_cv_metrics.csv"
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
        f"Missing required columns: {missing}"
    )

if train[["cpu_key", "suite", target]].isna().any().any():
    raise ValueError("Missing identifiers or targets.")

X = train[features].copy()
y = train[target].to_numpy()
groups = train["cpu_key"].to_numpy()

if not np.isfinite(y).all():
    raise ValueError("Invalid target values.")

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

numeric_transformer = Pipeline([
    (
        "imputer",
        SimpleImputer(strategy="median")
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
            f"Fold {fold}: Missing suites {missing_suites}"
        )

    print(
        f"Fold {fold} | "
        f"Train CPUs: {len(train_groups)} | "
        f"Validation CPUs: {len(val_groups)} | "
        f"Train rows: {len(tr_idx)} | "
        f"Validation rows: {len(val_idx)}"
    )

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
depth_values = [3, 5, 8, None]
leaf_values = [2, 4, 8]
feature_values = [1.0, 0.7]

configurations = []

for depth, leaf, max_features in product(
    depth_values,
    leaf_values,
    feature_values
):

    configurations.append({
        "n_estimators": 200,
        "max_depth": depth,
        "min_samples_leaf": leaf,
        "max_features": max_features,
        "random_state": 42,
        "n_jobs": 1
    })

print("HYPERPARAMETER SEARCH")

print(
    "Configurations:",
    len(configurations)
)

print(
    "Total cross-validation fits:",
    len(configurations) * len(splits)
)

results = []
fold_results = []

best_mae = np.inf
best_params = None
best_oof = None
best_config_id = None

for config_id, params in enumerate(
    configurations,
    start=1
):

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
                RandomForestRegressor(**params)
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
            "config_id": config_id,
            "fold": fold,
            "validation_cpus": len(
                set(groups[val_idx])
            ),
            "validation_records": len(val_idx),
            **params,
            **fold_metrics
        })

    if not np.isfinite(oof_predictions).all():
        raise ValueError(
            f"Invalid predictions: config {config_id}"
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
        "model": "Random Forest",
        "config_id": config_id,
        **params,
        **model_metrics
    })

    if model_metrics["MAE_log"] < best_mae:

        best_mae = model_metrics["MAE_log"]
        best_params = params.copy()
        best_oof = oof_predictions.copy()
        best_config_id = config_id

    print(
        f"Config {config_id:02d}/"
        f"{len(configurations)} | "
        f"Depth: {str(params['max_depth']):4s} | "
        f"Leaf: {params['min_samples_leaf']} | "
        f"Features: {params['max_features']} | "
        f"MAE: {model_metrics['MAE_log']:.4f} | "
        f"MAPE: {model_metrics['MAPE_percent']:.2f}%"
    )
results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    "MAE_log"
).reset_index(drop=True)

print("TOP 10 CONFIGURATIONS")

display_columns = [
    "config_id",
    "max_depth",
    "min_samples_leaf",
    "max_features",
    "MAE_log",
    "RMSE_log",
    "MAPE_percent",
    "Macro_MAPE_percent"
]

print(
    results_df[display_columns]
    .head(10)
    .round(4)
    .to_string(index=False)
)

print("BEST RANDOM FOREST")

print("Configuration ID:", best_config_id)

for key, value in best_params.items():
    print(f"{key}: {value}")

best_result = results_df.iloc[0]

print(
    f"Best MAE (log): "
    f"{best_result['MAE_log']:.4f}"
)

print(
    f"Best RMSE (log): "
    f"{best_result['RMSE_log']:.4f}"
)

print(
    f"Best MAPE: "
    f"{best_result['MAPE_percent']:.2f}%"
)
metric_columns = [
    "model",
    "MAE_log",
    "RMSE_log",
    "MAPE_percent",
    "Macro_MAPE_percent"
]

comparison = pd.concat([
    previous_metrics[metric_columns],
    results_df.head(1)[metric_columns]
], ignore_index=True)

baseline_mae = comparison.loc[
    comparison["model"] == "Median Baseline",
    "MAE_log"
].iloc[0]

comparison["MAE_improvement_percent"] = (
    (
        baseline_mae - comparison["MAE_log"]
    ) / baseline_mae
) * 100

comparison = comparison.sort_values(
    "MAE_log"
).reset_index(drop=True)

print("OVERALL MODEL COMPARISON")

print(
    comparison.round(4).to_string(index=False)
)

print(
    "\nBest overall CV model:",
    comparison.iloc[0]["model"]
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

final_pipeline = Pipeline([
    (
        "preprocessor",
        clone(preprocessor)
    ),
    (
        "regressor",
        RandomForestRegressor(**best_params)
    )
])

final_pipeline.fit(
    X,
    y_centered
)

model_bundle = {
    "model_name": "Random Forest",
    "pipeline": final_pipeline,
    "suite_medians": (
        full_suite_medians.to_dict()
    ),
    "direction_map": direction_map,
    "features": features,
    "target": target,
    "best_params": best_params
}

joblib.dump(
    model_bundle,
    models / "random_forest.joblib"
)

feature_names = (
    final_pipeline
    .named_steps["preprocessor"]
    .get_feature_names_out()
)

importance_values = (
    final_pipeline
    .named_steps["regressor"]
    .feature_importances_
)

importance_df = pd.DataFrame({
    "feature": feature_names,
    "importance": importance_values
})

importance_df = importance_df.sort_values(
    "importance",
    ascending=False
).reset_index(drop=True)

importance_df["importance_percent"] = (
    importance_df["importance"] * 100
)

print("RANDOM FOREST FEATURE IMPORTANCE")

print(
    importance_df.round(4).to_string(index=False)
)

best_raw = np.exp(best_oof * signs)

prediction_df = pd.DataFrame({
    "model": "Random Forest",
    "cpu_key": train["cpu_key"],
    "suite": train["suite"],
    "actual_target": y,
    "predicted_target": best_oof,
    "actual_performance": actual_performance,
    "predicted_performance": best_raw
})

prediction_df["absolute_percentage_error"] = (
    np.abs(
        prediction_df["actual_performance"]
        - prediction_df["predicted_performance"]
    )
    / prediction_df["actual_performance"]
) * 100

results_df.to_csv(
    results_dir / "random_forest_cv_metrics.csv",
    index=False
)

pd.DataFrame(fold_results).to_csv(
    results_dir / "random_forest_fold_metrics.csv",
    index=False
)

prediction_df.to_csv(
    results_dir / "random_forest_oof_predictions.csv",
    index=False
)

importance_df.to_csv(
    results_dir / "random_forest_feature_importance.csv",
    index=False
)

comparison.to_csv(
    results_dir / "model_comparison_cv.csv",
    index=False
)

print("SUCCESS")

print(
    "Configurations evaluated:",
    len(configurations)
)

print(
    "Cross-validation fits:",
    len(configurations) * len(splits)
)

print("Training CPUs:", train["cpu_key"].nunique())
print("OOF predictions:", len(prediction_df))
print("Held-out test data used: NO")

print(
    "Model saved:",
    models / "random_forest.joblib"
)

print("Results saved:", results)
