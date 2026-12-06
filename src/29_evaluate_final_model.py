from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import r2_score
root = Path(__file__).resolve().parents[1]

processed = root / "data" / "processed"
models = root / "models"
results = root / "results"
figures = results / "figures"

figures.mkdir(parents=True, exist_ok=True)
train = pd.read_csv(
    processed / "cpu_train.csv"
)

test = pd.read_csv(
    processed / "cpu_test.csv"
)

metadata = pd.read_csv(
    processed / "benchmark_metadata_final.csv"
)

cv_comparison = pd.read_csv(
    results / "final_cv_model_comparison.csv"
)

with open(
    models / "final_model_metadata.json",
    encoding="utf-8"
) as file:

    selection_metadata = json.load(file)

selected_model = selection_metadata[
    "selected_model"
]

print("FINAL EVALUATION DATA")

print("Training observations:", len(train))
print("Testing observations:", len(test))
print("Training CPUs:", train["cpu_key"].nunique())
print("Testing CPUs:", test["cpu_key"].nunique())
print("Testing suites:", test["suite"].nunique())
print("Previously selected model:", selected_model)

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

required = features + [
    target,
    "cpu_key",
    "performance"
]

for name, data in [
    ("Training", train),
    ("Testing", test)
]:

    missing = set(required) - set(data.columns)

    if missing:
        raise ValueError(
            f"{name}: Missing columns {missing}"
        )

    if data[
        ["cpu_key", "suite", target, "performance"]
    ].isna().any().any():

        raise ValueError(
            f"{name}: Missing required values."
        )

    if data.duplicated(
        ["cpu_key", "suite"]
    ).any():

        raise ValueError(
            f"{name}: Duplicate CPU-suite pairs."
        )

overlap = (
    set(train["cpu_key"])
    & set(test["cpu_key"])
)

if overlap:
    raise ValueError("CPU leakage detected.")

unknown_suites = (
    set(test["suite"])
    - set(train["suite"])
)

if unknown_suites:
    raise ValueError(
        f"Unknown testing suites: {unknown_suites}"
    )

print("CPU overlap:", len(overlap))
X_test = test[features].copy()

for column in numeric_features:

    X_test[column] = pd.to_numeric(
        X_test[column],
        errors="coerce"
    )

    X_test[column] = X_test[column].replace(
        [np.inf, -np.inf],
        np.nan
    )

    if (
        X_test[column].dropna() <= 0
    ).any():

        raise ValueError(
            f"Invalid numeric feature: {column}"
        )

y_test = test[target].to_numpy(dtype=float)

actual_performance = test[
    "performance"
].to_numpy(dtype=float)

if not np.isfinite(y_test).all():
    raise ValueError("Invalid testing targets.")

if not np.isfinite(actual_performance).all():
    raise ValueError("Invalid performance values.")

if (actual_performance <= 0).any():
    raise ValueError("Non-positive performance.")

print("\n========== TEST FEATURE MISSING VALUES ==========")

print(
    X_test.isna().sum().to_string()
)

direction_map = metadata.set_index(
    "suite"
)["direction"].to_dict()

directions = test["suite"].map(
    direction_map
)

if not directions.isin(
    ["HIGHER", "LOWER"]
).all():

    raise ValueError(
        "Invalid benchmark directions."
    )

signs = np.where(
    directions == "HIGHER",
    1.0,
    -1.0
)

reconstructed_actual = np.exp(
    y_test * signs
)

if not np.allclose(
    actual_performance,
    reconstructed_actual,
    rtol=1e-6,
    atol=1e-8
):

    raise ValueError(
        "Performance reconstruction mismatch."
    )

def predict_from_bundle(bundle, data):

    required_keys = {
        "pipeline",
        "suite_medians",
        "direction_map",
        "features",
        "target"
    }

    if not required_keys.issubset(
        bundle.keys()
    ):

        raise ValueError(
            "Incomplete model bundle."
        )

    if bundle["features"] != features:
        raise ValueError(
            "Model feature mismatch."
        )

    if bundle["target"] != target:
        raise ValueError(
            "Model target mismatch."
        )

    if bundle["direction_map"] != direction_map:
        raise ValueError(
            "Benchmark direction mismatch."
        )

    model_input = data[
        bundle["features"]
    ].copy()

    offsets = model_input["suite"].map(
        bundle["suite_medians"]
    )

    if offsets.isna().any():
        raise ValueError(
            "Missing benchmark offsets."
        )

    centered_predictions = bundle[
        "pipeline"
    ].predict(model_input)

    predictions = (
        centered_predictions
        + offsets.to_numpy()
    )

    if not np.isfinite(predictions).all():
        raise ValueError(
            "Invalid model predictions."
        )

    return predictions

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

if selected_model not in model_paths:
    raise ValueError(
        "Unexpected selected model."
    )

model_paths[selected_model] = (
    models / "final_model.joblib"
)

baseline_medians = (
    train.groupby("suite")[target]
    .median()
)

baseline_predictions = (
    test["suite"]
    .map(baseline_medians)
    .to_numpy()
)

if not np.isfinite(
    baseline_predictions
).all():

    raise ValueError(
        "Invalid baseline predictions."
    )

all_model_predictions = {
    "Median Baseline": baseline_predictions
}
print("MODEL PREDICTIONS")

for model_name, model_path in model_paths.items():

    bundle = joblib.load(model_path)

    predictions = predict_from_bundle(
        bundle,
        X_test
    )

    all_model_predictions[
        model_name
    ] = predictions

    print(
        f"{model_name:20s} | "
        f"Predictions: {len(predictions)}"
    )
prediction_frames = []

for model_name, predicted_target in (
    all_model_predictions.items()
):

    predicted_performance = np.exp(
        predicted_target * signs
    )

    if not np.isfinite(
        predicted_performance
    ).all():

        raise ValueError(
            f"Invalid performance: {model_name}"
        )

    if (predicted_performance <= 0).any():
        raise ValueError(
            f"Non-positive prediction: {model_name}"
        )

    frame = test.copy()

    frame["model"] = model_name

    frame["actual_target"] = y_test

    frame["predicted_target"] = (
        predicted_target
    )

    frame["actual_performance"] = (
        actual_performance
    )

    frame["predicted_performance"] = (
        predicted_performance
    )

    frame["is_selected_model"] = (
        model_name == selected_model
    )

    prediction_frames.append(frame)

predictions = pd.concat(
    prediction_frames,
    ignore_index=True
)

if len(predictions) != (
    len(test) * len(all_model_predictions)
):

    raise ValueError(
        "Prediction count mismatch."
    )

if predictions.duplicated(
    ["model", "cpu_key", "suite"]
).any():

    raise ValueError(
        "Duplicate predictions."
    )

metadata_columns = [
    "category",
    "unit",
    "direction"
]

predictions = predictions.drop(
    columns=metadata_columns,
    errors="ignore"
)

predictions = predictions.merge(
    metadata[
        ["suite"] + metadata_columns
    ],
    on="suite",
    how="left",
    validate="many_to_one"
)

if predictions[
    metadata_columns
].isna().any().any():

    raise ValueError(
        "Missing benchmark metadata."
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

    return summary.drop(
        columns=["MSE_log"]
    )
benchmark_metrics = summarize_errors(
    predictions,
    ["model", "category", "suite"]
)

r2_results = []

for (model_name, suite), group in (
    predictions.groupby(["model", "suite"])
):

    actual = group[
        "actual_target"
    ].to_numpy()

    predicted = group[
        "predicted_target"
    ].to_numpy()

    if (
        len(group) >= 2
        and np.ptp(actual) > 0
    ):

        r2 = r2_score(
            actual,
            predicted
        )

    else:
        r2 = np.nan

    r2_results.append({
        "model": model_name,
        "suite": suite,
        "R2_log": r2
    })

benchmark_metrics = benchmark_metrics.merge(
    pd.DataFrame(r2_results),
    on=["model", "suite"],
    validate="one_to_one"
)
overall_metrics = summarize_errors(
    predictions,
    ["model"]
)

macro_metrics = (
    benchmark_metrics.groupby("model")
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

overall_metrics = overall_metrics.merge(
    macro_metrics,
    on="model",
    validate="one_to_one"
)

baseline_mae = overall_metrics.loc[
    overall_metrics["model"] == "Median Baseline",
    "MAE_log"
].iloc[0]

overall_metrics[
    "MAE_improvement_percent"
] = (
    (
        baseline_mae
        - overall_metrics["MAE_log"]
    ) / baseline_mae
) * 100

overall_metrics["is_selected_model"] = (
    overall_metrics["model"] == selected_model
)

overall_metrics = overall_metrics.sort_values(
    "MAE_log"
).reset_index(drop=True)

print("FINAL HELD-OUT TEST results")

print(
    overall_metrics.round(4)
    .to_string(index=False)
)

print(
    "\nLowest test MAE model:",
    overall_metrics.iloc[0]["model"]
)

print(
    "Frozen selected model:",
    selected_model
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

selected_benchmarks = benchmark_metrics[
    benchmark_metrics["model"] == selected_model
].sort_values("MAPE_percent")

selected_workloads = workload_metrics[
    workload_metrics["model"] == selected_model
].sort_values("Macro_MAPE_percent")

print("SELECTED MODEL: BENCHMARK ERRORS")

print(
    selected_benchmarks.round(4)
    .to_string(index=False)
)

print("SELECTED MODEL: WORKLOAD ERRORS")

print(
    selected_workloads.round(4)
    .to_string(index=False)
)
ranking_results = []

for (model_name, suite), group in (
    predictions.groupby(["model", "suite"])
):

    group = group.copy()

    actual = group["actual_target"]
    predicted = group["predicted_target"]

    eligible = len(group) >= 5

    spearman = np.nan
    top1_hit = np.nan
    top3_hit = np.nan
    regret_percent = np.nan
    ranking_defined = (
        eligible
        and actual.nunique() > 1
        and predicted.nunique() > 1
    )

    if ranking_defined:

        actual_ranks = actual.rank(
            method="average"
        )

        predicted_ranks = predicted.rank(
            method="average"
        )

        spearman = actual_ranks.corr(
            predicted_ranks
        )

        actual_best_target = actual.max()

        actual_best_cpus = set(
            group.loc[
                actual == actual_best_target,
                "cpu_key"
            ]
        )


        ranked = group.sort_values(
            ["predicted_target", "cpu_key"],
            ascending=[False, True]
        )

        predicted_best = ranked.iloc[0]

        predicted_top3 = set(
            ranked.head(3)["cpu_key"]
        )

        top1_hit = int(
            predicted_best["cpu_key"]
            in actual_best_cpus
        )

        top3_hit = int(
            bool(
                actual_best_cpus
                & predicted_top3
            )
        )
        regret_percent = (
            1 - np.exp(
                predicted_best["actual_target"]
                - actual_best_target
            )
        ) * 100

    ranking_results.append({
        "model": model_name,
        "suite": suite,
        "category": group["category"].iloc[0],
        "candidate_cpus": len(group),
        "eligible_for_ranking": eligible,
        "ranking_defined": ranking_defined,
        "spearman_correlation": spearman,
        "top1_hit": top1_hit,
        "top3_hit": top3_hit,
        "recommendation_regret_percent":
            regret_percent
    })

ranking_metrics = pd.DataFrame(
    ranking_results
)

ranking_summary = (
    ranking_metrics.groupby("model")
    .agg(
        eligible_suites=(
            "eligible_for_ranking",
            "sum"
        ),
        ranked_suites=(
            "ranking_defined",
            "sum"
        ),
        Mean_Spearman=(
            "spearman_correlation",
            "mean"
        ),
        Top1_hit_rate=(
            "top1_hit",
            "mean"
        ),
        Top3_hit_rate=(
            "top3_hit",
            "mean"
        ),
        Mean_regret_percent=(
            "recommendation_regret_percent",
            "mean"
        )
    )
    .reset_index()
)

ranking_summary["Top1_hit_rate"] *= 100
ranking_summary["Top3_hit_rate"] *= 100

print("CPU RANKING EVALUATION")

print(
    ranking_summary.round(4)
    .to_string(index=False)
)

print("SELECTED MODEL: RANKING DETAILS")

print(
    ranking_metrics[
        ranking_metrics["model"] == selected_model
    ].round(4).to_string(index=False)
)
cv_test_comparison = cv_comparison[
    [
        "model",
        "MAE_log",
        "RMSE_log",
        "MAPE_percent",
        "Macro_MAPE_percent"
    ]
].merge(
    overall_metrics[
        [
            "model",
            "MAE_log",
            "RMSE_log",
            "MAPE_percent",
            "Macro_MAPE_percent"
        ]
    ],
    on="model",
    suffixes=("_CV", "_Test"),
    validate="one_to_one"
)

cv_test_comparison[
    "MAPE_gap_percentage_points"
] = (
    cv_test_comparison["MAPE_percent_Test"]
    - cv_test_comparison["MAPE_percent_CV"]
)

cv_test_comparison[
    "MAE_generalization_gap"
] = (
    cv_test_comparison["MAE_log_Test"]
    - cv_test_comparison["MAE_log_CV"]
)

print("\n========== CV VS HELD-OUT TEST ==========")

print(
    cv_test_comparison.round(4)
    .to_string(index=False)
)
selected_predictions = predictions[
    predictions["model"] == selected_model
].copy()

overall_metrics.to_csv(
    results / "test_model_comparison.csv",
    index=False
)

predictions.to_csv(
    results / "all_models_test_predictions.csv",
    index=False
)

selected_predictions.to_csv(
    results / "final_model_test_predictions.csv",
    index=False
)

benchmark_metrics.to_csv(
    results / "test_benchmark_metrics.csv",
    index=False
)

workload_metrics.to_csv(
    results / "test_workload_metrics.csv",
    index=False
)

ranking_metrics.to_csv(
    results / "test_ranking_metrics.csv",
    index=False
)

ranking_summary.to_csv(
    results / "test_ranking_summary.csv",
    index=False
)

cv_test_comparison.to_csv(
    results / "cv_vs_test_comparison.csv",
    index=False
)
sns.set_theme(style="whitegrid")

plt.rcParams["figure.dpi"] = 120

plot_data = overall_metrics.sort_values(
    "MAPE_percent",
    ascending=False
)

fig, ax = plt.subplots(figsize=(10, 5))

colors = [
    "#2E8B57"
    if model == selected_model
    else "#6B8EAD"
    for model in plot_data["model"]
]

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

ax.set_xlabel("Held-out test MAPE (%)")

ax.set_title(
    "CPUWise - Final Model Evaluation"
)

fig.tight_layout()

fig.savefig(
    figures / "test_model_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

comparison_long = cv_test_comparison.melt(
    id_vars="model",
    value_vars=[
        "MAPE_percent_CV",
        "MAPE_percent_Test"
    ],
    var_name="evaluation",
    value_name="MAPE_percent"
)

comparison_long["evaluation"] = (
    comparison_long["evaluation"].replace({
        "MAPE_percent_CV": "Cross-validation",
        "MAPE_percent_Test": "Held-out test"
    })
)

fig, ax = plt.subplots(figsize=(12, 6))

sns.barplot(
    data=comparison_long,
    x="model",
    y="MAPE_percent",
    hue="evaluation",
    ax=ax
)

ax.set_title(
    "CPUWise - Cross-validation vs Held-out Test"
)

ax.set_xlabel("Model")
ax.set_ylabel("MAPE (%)")

plt.xticks(rotation=20, ha="right")

fig.tight_layout()

fig.savefig(
    figures / "cv_vs_test_mape.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

plot_predictions = selected_predictions.copy()

plot_predictions["reference_target"] = (
    plot_predictions["suite"]
    .map(baseline_medians)
)

plot_predictions["actual_relative_log"] = (
    plot_predictions["actual_target"]
    - plot_predictions["reference_target"]
)

plot_predictions["predicted_relative_log"] = (
    plot_predictions["predicted_target"]
    - plot_predictions["reference_target"]
)

fig, ax = plt.subplots(figsize=(8, 7))

sns.scatterplot(
    data=plot_predictions,
    x="actual_relative_log",
    y="predicted_relative_log",
    hue="category",
    s=65,
    alpha=0.8,
    ax=ax
)

minimum = min(
    plot_predictions["actual_relative_log"].min(),
    plot_predictions["predicted_relative_log"].min()
)

maximum = max(
    plot_predictions["actual_relative_log"].max(),
    plot_predictions["predicted_relative_log"].max()
)

ax.plot(
    [minimum, maximum],
    [minimum, maximum],
    linestyle="--",
    color="red",
    label="Perfect prediction"
)

ax.set_aspect("equal", adjustable="box")

ax.set_xlabel(
    "Actual relative log performance"
)

ax.set_ylabel(
    "Predicted relative log performance"
)

ax.set_title(
    f"CPUWise - {selected_model}\n"
    "Actual vs Predicted Performance"
)

ax.legend(
    bbox_to_anchor=(1.02, 1),
    loc="upper left"
)

fig.tight_layout()

fig.savefig(
    figures / "test_actual_vs_predicted.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)
fig, ax = plt.subplots(figsize=(10, 5))

plot_data = selected_workloads.sort_values(
    "Macro_MAPE_percent",
    ascending=False
)

bars = ax.barh(
    plot_data["category"],
    plot_data["Macro_MAPE_percent"],
    color="#6B8EAD"
)

ax.bar_label(
    bars,
    fmt="%.2f%%",
    padding=4
)

ax.set_xlim(
    0,
    plot_data["Macro_MAPE_percent"].max() * 1.2
)

ax.set_xlabel("Held-out Macro MAPE (%)")

ax.set_title(
    "CPUWise - Selected Model Workload Errors"
)

fig.tight_layout()

fig.savefig(
    figures / "test_workload_errors.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

benchmark_pivot = benchmark_metrics.pivot(
    index="suite",
    columns="model",
    values="MAPE_percent"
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
    "CPUWise - Held-out Benchmark Errors"
)

ax.set_xlabel("Model")
ax.set_ylabel("Benchmark Suite")

plt.xticks(rotation=25, ha="right")

fig.tight_layout()

fig.savefig(
    figures / "test_benchmark_error_heatmap.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)
selected_result = overall_metrics[
    overall_metrics["model"] == selected_model
].iloc[0]

evaluation_summary = {
    "selected_model": selected_model,
    "selection_metric": "MAE_log",
    "training_cpus": int(
        train["cpu_key"].nunique()
    ),
    "testing_cpus": int(
        test["cpu_key"].nunique()
    ),
    "testing_records": len(test),
    "cpu_overlap": len(overlap),
    "test_metrics": {
        key: float(selected_result[key])
        for key in [
            "MAE_log",
            "RMSE_log",
            "MAPE_percent",
            "Macro_MAPE_percent",
            "MAE_improvement_percent"
        ]
    },
    "model_changed_after_testing": False
}

with open(
    results / "final_evaluation_summary.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        evaluation_summary,
        file,
        indent=4
    )
print("FINAL SELECTED MODEL")

print("Model:", selected_model)

print(
    f"Test MAE (log): "
    f"{selected_result['MAE_log']:.4f}"
)

print(
    f"Test RMSE (log): "
    f"{selected_result['RMSE_log']:.4f}"
)

print(
    f"Test MAPE: "
    f"{selected_result['MAPE_percent']:.2f}%"
)

print(
    f"Test Macro MAPE: "
    f"{selected_result['Macro_MAPE_percent']:.2f}%"
)

print(
    f"MAE improvement over baseline: "
    f"{selected_result['MAE_improvement_percent']:.2f}%"
)

print("SUCCESS")

print("Models evaluated:", len(all_model_predictions))
print("Testing CPUs:", test["cpu_key"].nunique())
print("Testing observations:", len(test))
print("Total test predictions:", len(predictions))
print("Selected model predictions:", len(selected_predictions))
print("Benchmark metric rows:", len(benchmark_metrics))
print("Workload metric rows:", len(workload_metrics))
print("Ranking metric rows:", len(ranking_metrics))
print("CPU overlap:", len(overlap))
print("Models retrained: NO")
print("Model changed after testing: NO")
print("Visualizations generated: 5")
print("Results saved:", results)
print("Figures saved:", figures)
