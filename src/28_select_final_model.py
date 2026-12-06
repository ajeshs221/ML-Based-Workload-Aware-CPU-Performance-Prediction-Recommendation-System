from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import GroupKFold
root = Path(__file__).resolve().parents[1]
processed = root / "data" / "processed"
models = root / "models"
results = root / "results"
figures = results / "figures"

figures.mkdir(parents=True, exist_ok=True)
train = pd.read_csv(
    processed / "ml_train_features.csv"
)

metadata = pd.read_csv(
    processed / "benchmark_metadata_final.csv"
)

comparison = pd.read_csv(
    results / "model_comparison_cv.csv"
)

linear_predictions = pd.read_csv(
    results / "linear_ridge_oof_predictions.csv"
)

rf_predictions = pd.read_csv(
    results / "random_forest_oof_predictions.csv"
)

gbr_predictions = pd.read_csv(
    results / "gradient_boosting_oof_predictions.csv"
)

print("DATA SUMMARY")

print("Training observations:", len(train))
print("Training CPUs:", train["cpu_key"].nunique())
print("Benchmark suites:", train["suite"].nunique())
print("Model families:", len(comparison))
comparison = comparison.sort_values(
    "MAE_log"
).reset_index(drop=True)

comparison.insert(
    0,
    "rank",
    np.arange(1, len(comparison) + 1)
)

best_model_name = comparison.iloc[0]["model"]

best_ridge_name = comparison.loc[
    comparison["model"].str.startswith("Ridge"),
    "model"
].iloc[0]

print("FINAL CV MODEL RANKING")

print(
    comparison.round(4).to_string(index=False)
)

print("\nSelected model:", best_model_name)
print("Selection criterion: Minimum log MAE")
groups = train["cpu_key"].to_numpy()

cv = GroupKFold(n_splits=5)

splits = list(
    cv.split(
        train,
        train["ml_target"],
        groups=groups
    )
)

baseline_oof = np.full(len(train), np.nan)

fold_ids = np.zeros(len(train), dtype=int)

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

    medians = (
        train.iloc[tr_idx]
        .groupby("suite")["ml_target"]
        .median()
    )

    baseline_oof[val_idx] = (
        train.iloc[val_idx]["suite"]
        .map(medians)
        .to_numpy()
    )

    fold_ids[val_idx] = fold

if not np.isfinite(baseline_oof).all():
    raise ValueError("Invalid baseline predictions.")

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

actual_target = train["ml_target"].to_numpy()

baseline_predictions = pd.DataFrame({
    "model": "Median Baseline",
    "cpu_key": train["cpu_key"],
    "suite": train["suite"],
    "actual_target": actual_target,
    "predicted_target": baseline_oof,
    "actual_performance": np.exp(
        actual_target * signs
    ),
    "predicted_performance": np.exp(
        baseline_oof * signs
    )
})
linear_best = linear_predictions[
    linear_predictions["model"].isin([
        "Linear Regression",
        best_ridge_name
    ])
].copy()

prediction_columns = [
    "model",
    "cpu_key",
    "suite",
    "actual_target",
    "predicted_target",
    "actual_performance",
    "predicted_performance"
]

predictions = pd.concat([
    baseline_predictions[prediction_columns],
    linear_best[prediction_columns],
    rf_predictions[prediction_columns],
    gbr_predictions[prediction_columns]
], ignore_index=True)

predictions["model"] = (
    predictions["model"].replace({
        best_ridge_name: "Ridge Regression"
    })
)

comparison["model"] = (
    comparison["model"].replace({
        best_ridge_name: "Ridge Regression"
    })
)

selected_family = (
    "Ridge Regression"
    if best_model_name.startswith("Ridge")
    else best_model_name
)
keys = ["cpu_key", "suite"]

if train.duplicated(keys).any():
    raise ValueError("Duplicate training keys.")

expected_keys = set(
    train[keys].itertuples(
        index=False,
        name=None
    )
)

for model_name, group in predictions.groupby("model"):

    if group.duplicated(keys).any():
        raise ValueError(
            f"Duplicate predictions: {model_name}"
        )

    observed_keys = set(
        group[keys].itertuples(
            index=False,
            name=None
        )
    )

    if observed_keys != expected_keys:
        raise ValueError(
            f"Incomplete predictions: {model_name}"
        )

if predictions["model"].nunique() != 5:
    raise ValueError("Expected five model families.")

numeric_columns = [
    "actual_target",
    "predicted_target",
    "actual_performance",
    "predicted_performance"
]

if not np.isfinite(
    predictions[numeric_columns].to_numpy()
).all():
    raise ValueError("Invalid prediction values.")

if (
    predictions[
        ["actual_performance", "predicted_performance"]
    ] <= 0
).any().any():
    raise ValueError("Non-positive performance values.")

print("OOF PREDICTION VALIDATION")

print(
    predictions.groupby("model")
    .size()
    .to_string()
)

print("Total OOF predictions:", len(predictions))
predictions = predictions.merge(
    metadata[
        ["suite", "category", "unit", "direction"]
    ],
    on="suite",
    how="left",
    validate="many_to_one"
)

fold_lookup = train[keys].copy()

fold_lookup["fold"] = fold_ids

fold_lookup["reference_target"] = actual_target

predictions = predictions.merge(
    fold_lookup,
    on=keys,
    how="left",
    validate="many_to_one"
)

if predictions[
    ["category", "direction", "fold", "reference_target"]
].isna().any().any():
    raise ValueError("Missing evaluation metadata.")

if not np.allclose(
    predictions["actual_target"],
    predictions["reference_target"]
):
    raise ValueError("Actual targets do not match.")

predictions = predictions.drop(
    columns=["reference_target"]
)
predictions["log_error"] = (
    predictions["predicted_target"]
    - predictions["actual_target"]
)

predictions["absolute_log_error"] = (
    predictions["log_error"].abs()
)

predictions["squared_log_error"] = (
    predictions["log_error"] ** 2
)

predictions["absolute_percentage_error"] = (
    (
        predictions["actual_performance"]
        - predictions["predicted_performance"]
    ).abs()
    / predictions["actual_performance"]
) * 100

def summarize_errors(data, group_columns):

    summary = (
        data.groupby(group_columns)
        .agg(
            records=("cpu_key", "size"),
            unique_cpus=("cpu_key", "nunique"),
            MAE_log=("absolute_log_error", "mean"),
            MSE_log=("squared_log_error", "mean"),
            MAPE_percent=(
                "absolute_percentage_error",
                "mean"
            )
        )
        .reset_index()
    )

    summary["RMSE_log"] = np.sqrt(
        summary["MSE_log"]
    )

    return summary.drop(columns=["MSE_log"])

overall_check = summarize_errors(
    predictions,
    ["model"]
)

metric_check = comparison.merge(
    overall_check,
    on="model",
    suffixes=("_saved", "_recomputed"),
    validate="one_to_one"
)

for metric in [
    "MAE_log",
    "RMSE_log",
    "MAPE_percent"
]:

    if not np.allclose(
        metric_check[f"{metric}_saved"],
        metric_check[f"{metric}_recomputed"],
        atol=1e-6,
        rtol=1e-6
    ):
        raise ValueError(
            f"Metric mismatch: {metric}"
        )

print("\nOverall CV metrics verified successfully.")

benchmark_metrics = summarize_errors(
    predictions,
    ["model", "category", "suite"]
)

selected_benchmarks = benchmark_metrics[
    benchmark_metrics["model"] == selected_family
].sort_values(
    "MAPE_percent"
)

print("SELECTED MODEL: BENCHMARK ERRORS")

print(
    selected_benchmarks[
        [
            "suite",
            "records",
            "unique_cpus",
            "MAE_log",
            "RMSE_log",
            "MAPE_percent"
        ]
    ].round(4).to_string(index=False)
)

workload_metrics = summarize_errors(
    predictions,
    ["model", "category"]
)

workload_macro = (
    benchmark_metrics
    .groupby(["model", "category"])
    .agg(
        Macro_MAPE_percent=(
            "MAPE_percent",
            "mean"
        ),
        Macro_MAE_log=(
            "MAE_log",
            "mean"
        )
    )
    .reset_index()
)

workload_metrics = workload_metrics.merge(
    workload_macro,
    on=["model", "category"],
    validate="one_to_one"
)

selected_workloads = workload_metrics[
    workload_metrics["model"] == selected_family
].sort_values(
    "Macro_MAPE_percent"
)

print("SELECTED MODEL: WORKLOAD ERRORS")

print(
    selected_workloads.round(4)
    .to_string(index=False)
)
fold_metrics = summarize_errors(
    predictions,
    ["model", "fold"]
)

stability = (
    fold_metrics.groupby("model")
    .agg(
        mean_fold_MAE=("MAE_log", "mean"),
        std_fold_MAE=("MAE_log", "std"),
        min_fold_MAE=("MAE_log", "min"),
        max_fold_MAE=("MAE_log", "max"),
        mean_fold_MAPE=("MAPE_percent", "mean"),
        std_fold_MAPE=("MAPE_percent", "std")
    )
    .reset_index()
    .sort_values("mean_fold_MAE")
)

print("CROSS-VALIDATION STABILITY")

print(
    stability.round(4).to_string(index=False)
)

print("SELECTED MODEL: FOLD results")

print(
    fold_metrics[
        fold_metrics["model"] == selected_family
    ].round(4).to_string(index=False)
)
model_paths = {
    "Linear Regression":
        models / "linear_regression.joblib",

    "Ridge Regression":
        models / "ridge_regression.joblib",

    "Random Forest":
        models / "random_forest.joblib",

    "Gradient Boosting":
        models / "gradient_boosting.joblib"
}

if selected_family not in model_paths:
    raise ValueError(
        "Selected model is not a feature-based model."
    )

selected_bundle = joblib.load(
    model_paths[selected_family]
)

required_bundle_keys = {
    "model_name",
    "pipeline",
    "suite_medians",
    "direction_map",
    "features",
    "target"
}

if not required_bundle_keys.issubset(
    selected_bundle.keys()
):
    raise ValueError("Incomplete model bundle.")

final_model_path = models / "final_model.joblib"

joblib.dump(
    selected_bundle,
    final_model_path
)

selection_metadata = {
    "selected_model": selected_family,
    "selected_configuration": best_model_name,
    "selection_metric": "MAE_log",
    "cv_folds": 5,
    "training_cpus": int(
        train["cpu_key"].nunique()
    ),
    "training_records": len(train),
    "cv_metrics": {
        column: float(comparison.iloc[0][column])
        for column in [
            "MAE_log",
            "RMSE_log",
            "MAPE_percent",
            "Macro_MAPE_percent"
        ]
    },
    "hyperparameters": selected_bundle[
        "pipeline"
    ].named_steps["regressor"].get_params(),
    "held_out_test_used_for_selection": False
}

with open(
    models / "final_model_metadata.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        selection_metadata,
        file,
        indent=4
    )

print("\n========== FINAL MODEL SAVED ==========")

print("Selected model:", selected_family)
print("Model path:", final_model_path)
comparison.to_csv(
    results / "final_cv_model_comparison.csv",
    index=False
)

predictions.to_csv(
    results / "all_models_oof_predictions.csv",
    index=False
)

benchmark_metrics.to_csv(
    results / "cv_benchmark_metrics.csv",
    index=False
)

workload_metrics.to_csv(
    results / "cv_workload_metrics.csv",
    index=False
)

fold_metrics.to_csv(
    results / "cv_fold_metrics.csv",
    index=False
)

stability.to_csv(
    results / "cv_model_stability.csv",
    index=False
)

sns.set_theme(style="whitegrid")

plt.rcParams["figure.dpi"] = 120

plot_data = comparison.sort_values(
    "MAPE_percent",
    ascending=False
)

colors = [
    "#2E8B57"
    if model == selected_family
    else "#6B8EAD"
    for model in plot_data["model"]
]

fig, ax = plt.subplots(figsize=(10, 5))

bars = ax.barh(
    plot_data["model"],
    plot_data["MAPE_percent"],
    color=colors
)

ax.bar_label(
    bars,
    fmt="%.2f%%",
    padding=4
)

ax.set_xlim(
    0,
    plot_data["MAPE_percent"].max() * 1.2
)

ax.set_xlabel("Cross-validation MAPE (%)")

ax.set_title(
    "CPUWise - Model Performance Comparison"
)

fig.tight_layout()

fig.savefig(
    figures / "cv_model_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

benchmark_pivot = benchmark_metrics.pivot(
    index="suite",
    columns="model",
    values="MAPE_percent"
)

benchmark_pivot = benchmark_pivot.reindex(
    columns=comparison["model"].tolist()
)

fig, ax = plt.subplots(figsize=(12, 8))

sns.heatmap(
    benchmark_pivot,
    annot=True,
    fmt=".1f",
    cmap="RdYlGn_r",
    linewidths=0.5,
    cbar_kws={"label": "MAPE (%)"},
    ax=ax
)

ax.set_title(
    "CPUWise - Benchmark Prediction Errors"
)

ax.set_xlabel("Machine Learning Model")
ax.set_ylabel("Benchmark Suite")

plt.xticks(rotation=25, ha="right")

fig.tight_layout()

fig.savefig(
    figures / "cv_benchmark_error_heatmap.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

fig, ax = plt.subplots(figsize=(12, 6))

sns.barplot(
    data=workload_metrics,
    x="category",
    y="Macro_MAPE_percent",
    hue="model",
    hue_order=comparison["model"].tolist(),
    ax=ax
)

ax.set_title(
    "CPUWise - Workload-Level Model Comparison"
)

ax.set_xlabel("Workload Category")

ax.set_ylabel(
    "Macro MAPE (%)"
)

ax.legend(
    title="Model",
    bbox_to_anchor=(1.02, 1),
    loc="upper left"
)

fig.tight_layout()

fig.savefig(
    figures / "cv_workload_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

fig, ax = plt.subplots(figsize=(11, 6))

sns.boxplot(
    data=fold_metrics,
    x="model",
    y="MAE_log",
    order=comparison["model"].tolist(),
    color="#A6BDD4",
    ax=ax
)

sns.stripplot(
    data=fold_metrics,
    x="model",
    y="MAE_log",
    order=comparison["model"].tolist(),
    color="#263238",
    size=5,
    jitter=False,
    ax=ax
)

ax.set_title(
    "CPUWise - Cross-Validation Stability"
)

ax.set_xlabel("Model")
ax.set_ylabel("Log MAE")

plt.xticks(rotation=20, ha="right")

fig.tight_layout()

fig.savefig(
    figures / "cv_model_stability.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)
selected_predictions = predictions[
    predictions["model"] == selected_family
]

fig, ax = plt.subplots(figsize=(10, 5))

sns.histplot(
    data=selected_predictions,
    x="log_error",
    bins=25,
    kde=True,
    ax=ax
)

ax.axvline(
    0,
    color="red",
    linestyle="--"
)

ax.set_title(
    f"CPUWise - {selected_family} Error Distribution"
)

ax.set_xlabel(
    "Predicted Log Target - Actual Log Target"
)

ax.set_ylabel("Frequency")

fig.tight_layout()

fig.savefig(
    figures / "cv_selected_model_error_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)
print("SUCCESS")
print("Model families compared:", len(comparison))
print("Total OOF predictions:", len(predictions))
print("Benchmark metric rows:", len(benchmark_metrics))
print("Workload metric rows:", len(workload_metrics))
print("Fold metric rows:", len(fold_metrics))
print("Selected model:", selected_family)
print("Held-out test data used: NO")
print("Visualizations generated: 5")
print("Final model saved:", final_model_path)
print("Results saved:", results)
print("Figures saved:", figures)
