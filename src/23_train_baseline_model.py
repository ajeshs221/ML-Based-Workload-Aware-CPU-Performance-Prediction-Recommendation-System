from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.dummy import DummyRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    mean_absolute_percentage_error,
    r2_score
)
root = Path(__file__).resolve().parents[1]
processed = root / "data" / "processed"
models_dir = root / "models"
results = root / "results"
models_dir.mkdir(parents=True, exist_ok=True)
results.mkdir(parents=True, exist_ok=True)
train = pd.read_csv(processed / "cpu_train.csv")
test = pd.read_csv(processed / "cpu_test.csv")
print("DATASET SUMMARY")
print("Training rows:", len(train))
print("Testing rows:", len(test))
print("Training CPUs:", train["cpu_key"].nunique())
print("Testing CPUs:", test["cpu_key"].nunique())
required = [
    "cpu_key",
    "suite",
    "category",
    "direction",
    "performance",
    "ml_target"
]
for name, data in [("train", train), ("test", test)]:

    missing = set(required) - set(data.columns)

    if missing:
        raise ValueError(
            f"{name}: Missing columns {missing}"
        )

    if data[required].isna().any().any():
        raise ValueError(
            f"{name}: Missing required values"
        )

    if not np.isfinite(data["ml_target"]).all():
        raise ValueError(
            f"{name}: Invalid ML targets"
        )

    if (data["performance"] <= 0).any():
        raise ValueError(
            f"{name}: Invalid performance values"
        )

    if not data["direction"].isin(
        ["HIGHER", "LOWER"]
    ).all():
        raise ValueError(
            f"{name}: Invalid directions"
        )

overlap = set(train["cpu_key"]) & set(test["cpu_key"])

if overlap:
    raise ValueError("CPU leakage detected.")

models = {}
predictions = []
metrics = []
print("TRAINING BASELINE models")

for suite in sorted(train["suite"].unique()):

    train_suite = train[
        train["suite"] == suite
    ].copy()

    test_suite = test[
        test["suite"] == suite
    ].copy()

    if test_suite.empty:
        raise ValueError(
            f"No test observations for {suite}"
        )
    X_train = np.zeros((len(train_suite), 1))
    X_test = np.zeros((len(test_suite), 1))

    y_train = train_suite["ml_target"].to_numpy()
    y_test = test_suite["ml_target"].to_numpy()

    model = DummyRegressor(strategy="median")

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    models[suite] = model
    direction = test_suite["direction"].to_numpy()

    predicted_performance = np.exp(
        np.where(
            direction == "HIGHER",
            y_pred,
            -y_pred
        )
    )

    actual_performance = (
        test_suite["performance"].to_numpy()
    )

    mae = mean_absolute_error(y_test, y_pred)

    rmse = np.sqrt(
        mean_squared_error(y_test, y_pred)
    )

    mape = mean_absolute_percentage_error(
        actual_performance,
        predicted_performance
    ) * 100

    if len(y_test) >= 2 and np.var(y_test) > 0:
        r2 = r2_score(y_test, y_pred)
    else:
        r2 = np.nan

    metrics.append({
        "model": "Median Baseline",
        "suite": suite,
        "category": test_suite["category"].iloc[0],
        "train_records": len(train_suite),
        "test_records": len(test_suite),
        "MAE_log": mae,
        "RMSE_log": rmse,
        "MAPE_percent": mape,
        "R2": r2
    })

    test_suite["model"] = "Median Baseline"
    test_suite["predicted_target"] = y_pred

    test_suite["predicted_performance"] = (
        predicted_performance
    )

    test_suite["absolute_percentage_error"] = (
        np.abs(
            actual_performance -
            predicted_performance
        ) / actual_performance
    ) * 100

    predictions.append(test_suite)

    print(
        f"{suite:25s} | "
        f"Train: {len(train_suite):2d} | "
        f"Test: {len(test_suite):2d} | "
        f"MAPE: {mape:.2f}%"
    )

metrics_df = pd.DataFrame(metrics)

predictions_df = pd.concat(
    predictions,
    ignore_index=True
)

assert len(predictions_df) == len(test)

overall_mae = mean_absolute_error(
    predictions_df["ml_target"],
    predictions_df["predicted_target"]
)

overall_rmse = np.sqrt(
    mean_squared_error(
        predictions_df["ml_target"],
        predictions_df["predicted_target"]
    )
)

overall_mape = mean_absolute_percentage_error(
    predictions_df["performance"],
    predictions_df["predicted_performance"]
) * 100

macro_mape = metrics_df["MAPE_percent"].mean()

overall_df = pd.DataFrame([{
    "model": "Median Baseline",
    "MAE_log": overall_mae,
    "RMSE_log": overall_rmse,
    "MAPE_percent": overall_mape,
    "Macro_MAPE_percent": macro_mape,
    "test_records": len(predictions_df),
    "test_cpus": test["cpu_key"].nunique()
}])

print("BENCHMARK METRICS")

print(
    metrics_df.round(4).to_string(index=False)
)

print("OVERALL BASELINE PERFORMANCE")

print(f"MAE (log): {overall_mae:.4f}")
print(f"RMSE (log): {overall_rmse:.4f}")
print(f"MAPE: {overall_mape:.2f}%")
print(f"Macro MAPE: {macro_mape:.2f}%")
joblib.dump(
    models,
    models_dir / "median_baseline.joblib"
)

metrics_df.to_csv(
    results / "baseline_benchmark_metrics.csv",
    index=False
)

predictions_df.to_csv(
    results / "baseline_predictions.csv",
    index=False
)

overall_df.to_csv(
    results / "baseline_overall_metrics.csv",
    index=False
)

print("SUCCESS")

print("Models trained:", len(models))
print("Predictions generated:", len(predictions_df))

print("Model saved:", models_dir / "median_baseline.joblib")
print("Results saved:", results)
