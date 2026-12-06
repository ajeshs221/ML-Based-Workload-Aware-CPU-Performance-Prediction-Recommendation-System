from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_absolute_error
root = Path(__file__).resolve().parents[1]

processed = root / "data" / "processed"
models = root / "models"
results = root / "results"
figures = results / "figures"

figures.mkdir(parents=True, exist_ok=True)

bundle = joblib.load(
    models / "final_model.joblib"
)

test = pd.read_csv(
    processed / "cpu_test.csv"
)

saved_predictions = pd.read_csv(
    results / "final_model_test_predictions.csv"
)

pipeline = bundle["pipeline"]
features = bundle["features"]
target = bundle["target"]

hardware_features = [
    "cores",
    "threads",
    "base_clock_ghz",
    "boost_clock_ghz",
    "reported_tdp_w",
    "manufacturer"
]

X = test[features].copy()
y = test[target].to_numpy(dtype=float)

print("DATA SUMMARY")

print("Model:", bundle["model_name"])
print("Testing CPUs:", test["cpu_key"].nunique())
print("Testing observations:", len(test))
print("Input features:", len(features))

def predict_target(data):

    offsets = data["suite"].map(
        bundle["suite_medians"]
    )

    if offsets.isna().any():
        raise ValueError("Missing suite offsets.")

    predictions = (
        pipeline.predict(data[features])
        + offsets.to_numpy()
    )

    if not np.isfinite(predictions).all():
        raise ValueError("Invalid predictions.")

    return predictions


original_predictions = predict_target(X)

original_mae = mean_absolute_error(
    y,
    original_predictions
)

verification = test[
    ["cpu_key", "suite"]
].copy()

verification["recomputed_target"] = (
    original_predictions
)

verification = verification.merge(
    saved_predictions[
        ["cpu_key", "suite", "predicted_target"]
    ],
    on=["cpu_key", "suite"],
    validate="one_to_one"
)

if len(verification) != len(test):
    raise ValueError("Prediction coverage mismatch.")

if not np.allclose(
    verification["recomputed_target"],
    verification["predicted_target"],
    rtol=1e-6,
    atol=1e-8
):
    raise ValueError("Frozen model prediction mismatch.")

print("MODEL VERIFICATION")

print("Original test MAE:", round(original_mae, 4))
print("Saved predictions reproduced: YES")
feature_names = (
    pipeline
    .named_steps["preprocessor"]
    .get_feature_names_out()
)

importance_values = (
    pipeline
    .named_steps["regressor"]
    .feature_importances_
)

importance = pd.DataFrame({
    "encoded_feature": feature_names,
    "importance": importance_values
})

def original_feature_name(name):

    name = name.split("__", 1)[-1]

    if name.startswith("suite_"):
        return "suite"

    if name.startswith("manufacturer_"):
        return "manufacturer"

    return name


importance["feature"] = (
    importance["encoded_feature"]
    .apply(original_feature_name)
)

aggregated_importance = (
    importance.groupby("feature")["importance"]
    .sum()
    .reset_index()
)

aggregated_importance["importance_percent"] = (
    aggregated_importance["importance"] * 100
)

aggregated_importance = (
    aggregated_importance.sort_values(
        "importance",
        ascending=False
    ).reset_index(drop=True)
)

print("IMPURITY FEATURE IMPORTANCE")

print(
    aggregated_importance.round(4)
    .to_string(index=False)
)
cpu_consistency = (
    test.groupby("cpu_key")[hardware_features]
    .nunique(dropna=False)
)

if (cpu_consistency > 1).any().any():
    raise ValueError(
        "Inconsistent hardware specifications "
        "within a CPU model."
    )

cpu_specs = (
    test[["cpu_key"] + hardware_features]
    .drop_duplicates("cpu_key")
    .set_index("cpu_key")
)

cpu_keys = cpu_specs.index.to_numpy()
print("PERMUTATION SETUP")

print("Unique CPU specification records:", len(cpu_specs))
print("CPU-level shuffling: YES")
print("Permutation repetitions: 50")
feature_groups = {
    "cores": ["cores"],
    "threads": ["threads"],
    "base_clock_ghz": ["base_clock_ghz"],
    "boost_clock_ghz": ["boost_clock_ghz"],
    "reported_tdp_w": ["reported_tdp_w"],
    "manufacturer": ["manufacturer"],
    "cores_and_threads": ["cores", "threads"],
    "all_hardware_features": hardware_features
}

N_REPEATS = 50

rng = np.random.default_rng(42)

permutations = [
    rng.permutation(len(cpu_specs))
    for _ in range(N_REPEATS)
]

permutation_results = []

for group_name, columns in feature_groups.items():

    for repeat, order in enumerate(
        permutations,
        start=1
    ):

        shuffled_specs = (
            cpu_specs.iloc[order][columns]
            .copy()
        )
        shuffled_specs.index = cpu_keys

        X_permuted = X.copy()

        for column in columns:

            X_permuted[column] = (
                test["cpu_key"]
                .map(shuffled_specs[column])
                .to_numpy()
            )

        shuffled_predictions = predict_target(
            X_permuted
        )

        shuffled_mae = mean_absolute_error(
            y,
            shuffled_predictions
        )

        permutation_results.append({
            "feature_group": group_name,
            "repeat": repeat,
            "original_MAE_log": original_mae,
            "permuted_MAE_log": shuffled_mae,
            "MAE_increase": (
                shuffled_mae - original_mae
            )
        })

permutation_details = pd.DataFrame(
    permutation_results
)

permutation_summary = (
    permutation_details.groupby("feature_group")
    .agg(
        mean_permuted_MAE=(
            "permuted_MAE_log", "mean"
        ),
        mean_MAE_increase=(
            "MAE_increase", "mean"
        ),
        std_MAE_increase=(
            "MAE_increase", "std"
        ),
        min_MAE_increase=(
            "MAE_increase", "min"
        ),
        max_MAE_increase=(
            "MAE_increase", "max"
        )
    )
    .reset_index()
    .sort_values(
        "mean_MAE_increase",
        ascending=False
    )
)

permutation_summary["MAE_increase_percent"] = (
    permutation_summary["mean_MAE_increase"]
    / original_mae
) * 100

print("PERMUTATION FEATURE IMPORTANCE")

print(
    permutation_summary.round(4)
    .to_string(index=False)
)
errors = saved_predictions.copy()

errors["signed_percentage_error"] = (
    (
        errors["predicted_performance"]
        - errors["actual_performance"]
    )
    / errors["actual_performance"]
) * 100

errors["prediction_bias_log"] = (
    errors["predicted_target"]
    - errors["actual_target"]
)

errors["boost_clock_status"] = np.where(
    errors["boost_clock_ghz"].isna(),
    "Missing - Imputed",
    "Available"
)

errors["prediction_direction"] = np.select(
    [
        errors["prediction_bias_log"] > 1e-9,
        errors["prediction_bias_log"] < -1e-9
    ],
    [
        "Overestimated",
        "Underestimated"
    ],
    default="Exact"
)
def summarize_errors(data, group_columns):

    summary = (
        data.groupby(group_columns)
        .agg(
            records=("cpu_key", "size"),
            unique_cpus=("cpu_key", "nunique"),
            MAE_log=("absolute_log_error", "mean"),
            MSE_log=("squared_log_error", "mean"),
            MAPE_percent=(
                "absolute_percentage_error", "mean"
            ),
            mean_bias_log=(
                "prediction_bias_log", "mean"
            ),
            median_APE_percent=(
                "absolute_percentage_error", "median"
            ),
            max_APE_percent=(
                "absolute_percentage_error", "max"
            )
        )
        .reset_index()
    )

    summary["RMSE_log"] = np.sqrt(
        summary["MSE_log"]
    )

    return summary.drop(columns=["MSE_log"])
manufacturer_errors = summarize_errors(
    errors,
    ["manufacturer"]
)

print("MANUFACTURER ERROR ANALYSIS")

print(
    manufacturer_errors.round(4)
    .to_string(index=False)
)
cpu_errors = summarize_errors(
    errors,
    ["cpu_key", "manufacturer"]
)

cpu_errors = cpu_errors.sort_values(
    "MAPE_percent",
    ascending=False
)

print("CPU-LEVEL ERROR ANALYSIS")

print(
    cpu_errors.round(4)
    .to_string(index=False)
)
missing_boost_errors = summarize_errors(
    errors,
    ["boost_clock_status"]
)

print("BOOST CLOCK AVAILABILITY")

print(
    missing_boost_errors.round(4)
    .to_string(index=False)
)
benchmark_bias = summarize_errors(
    errors,
    ["category", "suite"]
)

benchmark_bias = benchmark_bias.sort_values(
    "mean_bias_log",
    ascending=False
)

print("BENCHMARK PREDICTION BIAS")

print(
    benchmark_bias[
        [
            "suite",
            "records",
            "MAPE_percent",
            "mean_bias_log"
        ]
    ].round(4).to_string(index=False)
)

print("\nOverall mean log bias:")

print(
    round(
        errors["prediction_bias_log"].mean(),
        4
    )
)

print("\nPrediction direction counts:")

print(
    errors["prediction_direction"]
    .value_counts()
    .to_string()
)
threshold_results = []

for threshold in [5, 10, 15, 20, 30, 50]:

    count = int(
        (
            errors["absolute_percentage_error"]
            <= threshold
        ).sum()
    )

    threshold_results.append({
        "error_threshold_percent": threshold,
        "predictions_within_threshold": count,
        "total_predictions": len(errors),
        "coverage_percent": (
            count / len(errors)
        ) * 100
    })

threshold_summary = pd.DataFrame(
    threshold_results
)

print("ERROR THRESHOLD ANALYSIS")

print(
    threshold_summary.round(4)
    .to_string(index=False)
)
worst_predictions = errors.sort_values(
    "absolute_percentage_error",
    ascending=False
).head(10)

display_columns = [
    "cpu_key",
    "manufacturer",
    "suite",
    "actual_performance",
    "predicted_performance",
    "absolute_percentage_error",
    "prediction_direction",
    "boost_clock_status"
]

print("TOP 10 WORST PREDICTIONS")

print(
    worst_predictions[display_columns]
    .round(4)
    .to_string(index=False)
)
numpy_results = errors[
    errors["suite"] == "pts-numpy"
].copy()

if numpy_results.empty:
    raise ValueError("NumPy test results unavailable.")

numpy_results["actual_rank"] = (
    numpy_results["actual_target"]
    .rank(
        ascending=False,
        method="min"
    ).astype(int)
)

numpy_results["predicted_rank"] = (
    numpy_results["predicted_target"]
    .rank(
        ascending=False,
        method="min"
    ).astype(int)
)

numpy_results["rank_difference"] = (
    numpy_results["predicted_rank"]
    - numpy_results["actual_rank"]
)

numpy_results = numpy_results.sort_values(
    ["predicted_target", "cpu_key"],
    ascending=[False, True]
)

numpy_columns = [
    "cpu_key",
    "manufacturer",
    "cores",
    "threads",
    "base_clock_ghz",
    "boost_clock_ghz",
    "actual_performance",
    "predicted_performance",
    "actual_rank",
    "predicted_rank",
    "absolute_percentage_error"
]

print("NUMPY RANKING ANALYSIS")

print(
    numpy_results[numpy_columns]
    .round(4)
    .to_string(index=False)
)

actual_best = numpy_results.sort_values(
    ["actual_target", "cpu_key"],
    ascending=[False, True]
).iloc[0]

predicted_best = numpy_results.iloc[0]

print("\nActual best CPU:", actual_best["cpu_key"])

print(
    "Actual best performance:",
    actual_best["actual_performance"]
)

print(
    "Predicted best CPU:",
    predicted_best["cpu_key"]
)

print(
    "Recommended CPU actual performance:",
    predicted_best["actual_performance"]
)

print(
    "Actual best CPU predicted rank:",
    actual_best["predicted_rank"]
)

regret = (
    1 - np.exp(
        predicted_best["actual_target"]
        - actual_best["actual_target"]
    )
) * 100

print(
    f"NumPy recommendation regret: {regret:.2f}%"
)
output_files = {
    "xai_impurity_importance.csv":
        aggregated_importance,

    "xai_encoded_feature_importance.csv":
        importance,

    "xai_permutation_importance.csv":
        permutation_summary,

    "xai_permutation_details.csv":
        permutation_details,

    "error_analysis_manufacturer.csv":
        manufacturer_errors,

    "error_analysis_cpu.csv":
        cpu_errors,

    "error_analysis_missing_boost.csv":
        missing_boost_errors,

    "error_analysis_benchmark_bias.csv":
        benchmark_bias,

    "error_analysis_thresholds.csv":
        threshold_summary,

    "error_analysis_worst_predictions.csv":
        worst_predictions,

    "error_analysis_numpy_ranking.csv":
        numpy_results,

    "error_analysis_all_predictions.csv":
        errors
}

for filename, dataframe in output_files.items():

    dataframe.to_csv(
        results / filename,
        index=False
    )

sns.set_theme(style="whitegrid")

plt.rcParams["figure.dpi"] = 120

plot_data = aggregated_importance.sort_values(
    "importance_percent"
)

fig, ax = plt.subplots(figsize=(10, 5))

bars = ax.barh(
    plot_data["feature"],
    plot_data["importance_percent"],
    color="#4682B4"
)

ax.bar_label(
    bars,
    fmt="%.2f%%",
    padding=4
)

ax.set_xlim(
    0,
    plot_data["importance_percent"].max() * 1.2
)

ax.set_xlabel("Impurity-based importance (%)")

ax.set_title(
    "CPUWise - Gradient Boosting Feature Importance"
)

fig.tight_layout()

fig.savefig(
    figures / "xai_impurity_importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)
plot_data = permutation_summary.sort_values(
    "mean_MAE_increase"
)

fig, ax = plt.subplots(figsize=(11, 6))

ax.barh(
    plot_data["feature_group"],
    plot_data["mean_MAE_increase"],
    xerr=plot_data["std_MAE_increase"],
    capsize=4,
    color="#4682B4"
)

ax.axvline(
    0,
    color="black",
    linestyle="--"
)

ax.set_xlabel(
    "Mean increase in test log MAE"
)

ax.set_title(
    "CPUWise - CPU-Grouped Permutation Importance"
)

fig.tight_layout()

fig.savefig(
    figures / "xai_permutation_importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)
plot_data = cpu_errors.sort_values(
    "MAPE_percent"
)

fig, ax = plt.subplots(figsize=(11, 7))

bars = ax.barh(
    plot_data["cpu_key"],
    plot_data["MAPE_percent"],
    color="#4682B4"
)

ax.bar_label(
    bars,
    fmt="%.1f%%",
    padding=4
)

ax.set_xlim(
    0,
    plot_data["MAPE_percent"].max() * 1.2
)

ax.set_xlabel("Test MAPE (%)")

ax.set_title(
    "CPUWise - Prediction Error by CPU"
)

fig.tight_layout()

fig.savefig(
    figures / "error_by_cpu.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

plot_data = benchmark_bias.sort_values(
    "mean_bias_log"
)

colors = np.where(
    plot_data["mean_bias_log"] >= 0,
    "#4682B4",
    "#D97757"
)

fig, ax = plt.subplots(figsize=(11, 6))

ax.barh(
    plot_data["suite"],
    plot_data["mean_bias_log"],
    color=colors
)

ax.axvline(
    0,
    color="black",
    linestyle="--"
)

ax.set_xlabel(
    "Mean predicted minus actual log target"
)

ax.set_title(
    "CPUWise - Benchmark Prediction Bias"
)

fig.tight_layout()

fig.savefig(
    figures / "error_benchmark_bias.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)
plot_data = numpy_results.sort_values(
    "actual_performance"
)

positions = np.arange(len(plot_data))

fig, ax = plt.subplots(figsize=(11, 7))

ax.barh(
    positions - 0.18,
    plot_data["actual_performance"],
    height=0.36,
    label="Actual"
)

ax.barh(
    positions + 0.18,
    plot_data["predicted_performance"],
    height=0.36,
    label="Predicted"
)

ax.set_yticks(positions)

ax.set_yticklabels(
    plot_data["cpu_key"]
)

ax.set_xlabel("NumPy benchmark score")

ax.set_title(
    "CPUWise - NumPy Actual vs Predicted Performance"
)

ax.legend()

fig.tight_layout()

fig.savefig(
    figures / "error_numpy_ranking.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)
print("SUCCESS")

print("Model:", bundle["model_name"])
print("Testing CPUs:", len(cpu_specs))
print("Analyzed predictions:", len(errors))

print(
    "Aggregated impurity features:",
    len(aggregated_importance)
)

print(
    "Permutation feature groups:",
    len(feature_groups)
)

print(
    "Permutation evaluations:",
    len(permutation_details)
)

print(
    "Manufacturer groups:",
    len(manufacturer_errors)
)

print(
    "CPU error records:",
    len(cpu_errors)
)

print(
    "NumPy ranking records:",
    len(numpy_results)
)

print("CSV files generated:", len(output_files))
print("Visualizations generated: 5")
print("Model retrained: NO")
print("Model modified: NO")
print("Results saved:", results)
print("Figures saved:", figures)
