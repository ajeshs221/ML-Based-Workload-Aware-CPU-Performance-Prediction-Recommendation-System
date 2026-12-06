import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

root = Path(__file__).resolve().parents[1]
processed = root / "data" / "processed"
models = root / "models"
results = root / "results"
figures = results / "figures"

WORKLOAD_LABELS = {
    "Development": "Software Development",
    "Rendering": "3D Rendering",
    "Scientific": "Scientific Computing",
    "Media": "Media Processing",
    "Compression": "Data Compression",
    "Overall": "Overall Performance",
}
RANKINGS_FILE = results / "recommendation_rankings.csv"
USER_RESULTS_FILE = results / "recommendation_user_results.csv"


def recommend_cpus(recommendations, workload, manufacturer="Any",
                   max_tdp=None, top_n=3):
    if workload not in set(recommendations["category"]):
        raise ValueError(f"Unknown workload: {workload}")
    if manufacturer not in ["Any", "AMD", "Intel"]:
        raise ValueError("Invalid manufacturer.")
    if isinstance(top_n, bool) or not isinstance(top_n, (int, np.integer)) or top_n < 1:
        raise ValueError("top_n must be a positive integer.")
    if max_tdp is not None:
        max_tdp = float(max_tdp)
        if not np.isfinite(max_tdp) or max_tdp <= 0:
            raise ValueError("TDP limit must be positive and finite.")

    candidates = recommendations.loc[
        recommendations["category"].eq(workload)
    ].copy()
    if manufacturer != "Any":
        candidates = candidates.loc[candidates["manufacturer"].eq(manufacturer)]
    if max_tdp is not None:
        candidates = candidates.loc[candidates["reported_tdp_w"].le(max_tdp)]

    candidates = candidates.sort_values(
        ["score", "cpu_key"], ascending=[False, True]
    ).head(top_n).copy().reset_index(drop=True)
    candidates["recommendation_rank"] = np.arange(1, len(candidates) + 1)
    return candidates


def build_recommendation_data():
    figures.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(
        processed / "cpu_ml_targets.csv"
    )

    train = pd.read_csv(
        processed / "cpu_train.csv"
    )

    test = pd.read_csv(
        processed / "cpu_test.csv"
    )

    metadata = pd.read_csv(
        processed / "benchmark_metadata_final.csv"
    )

    bundle = joblib.load(
        models / "final_model.joblib"
    )

    pipeline = bundle["pipeline"]
    features = bundle["features"]

    hardware_features = [
        "cores",
        "threads",
        "base_clock_ghz",
        "boost_clock_ghz",
        "reported_tdp_w",
        "manufacturer"
    ]

    print("SOURCE DATA")

    print("Model:", bundle["model_name"])
    print("Observed records:", len(data))
    print("Unique CPUs:", data["cpu_key"].nunique())
    print("Benchmark suites:", metadata["suite"].nunique())
    print("Workload categories:", metadata["category"].nunique())
    if data.duplicated(["cpu_key", "suite"]).any():
        raise ValueError("Duplicate CPU-suite records.")

    if metadata["suite"].duplicated().any():
        raise ValueError("Duplicate benchmark metadata.")

    if not metadata["direction"].isin(
        ["HIGHER", "LOWER"]
    ).all():
        raise ValueError("Invalid benchmark directions.")

    if set(data["suite"]) != set(metadata["suite"]):
        raise ValueError("Benchmark coverage mismatch.")

    if (
        data.groupby("cpu_key")[hardware_features]
        .nunique(dropna=False) > 1
    ).any().any():

        raise ValueError(
            "Inconsistent CPU specifications."
        )

    train_cpus = set(train["cpu_key"])
    test_cpus = set(test["cpu_key"])

    if train_cpus & test_cpus:
        raise ValueError("CPU split overlap detected.")

    if train_cpus | test_cpus != set(data["cpu_key"]):
        raise ValueError("CPU coverage mismatch.")
    catalog_columns = [
        "cpu_key",
        "spec_name"
    ] + hardware_features

    cpu_catalog = (
        data[catalog_columns]
        .drop_duplicates("cpu_key")
        .sort_values("cpu_key")
        .reset_index(drop=True)
    )

    cpu_catalog["model_split"] = np.where(
        cpu_catalog["cpu_key"].isin(train_cpus),
        "Training CPU",
        "Held-out CPU"
    )

    cpu_catalog["boost_clock_status"] = np.where(
        cpu_catalog["boost_clock_ghz"].isna(),
        "Missing - Imputed",
        "Available"
    )

    print("CPU CATALOG")

    print("Unique CPUs:", len(cpu_catalog))

    print(
        cpu_catalog["manufacturer"]
        .value_counts()
        .to_string()
    )

    print(
        "\nMissing boost clock CPUs:",
        cpu_catalog["boost_clock_ghz"].isna().sum()
    )
    benchmark_catalog = metadata[
        ["suite", "category", "unit", "direction"]
    ].copy()

    prediction_grid = cpu_catalog.merge(
        benchmark_catalog,
        how="cross"
    )

    expected_records = (
        len(cpu_catalog) * len(benchmark_catalog)
    )

    if len(prediction_grid) != expected_records:
        raise ValueError("Prediction grid size mismatch.")

    if prediction_grid.duplicated(
        ["cpu_key", "suite"]
    ).any():
        raise ValueError("Duplicate prediction combinations.")

    print("PREDICTION GRID")

    print("CPUs:", len(cpu_catalog))
    print("Benchmarks:", len(benchmark_catalog))
    print("Total combinations:", len(prediction_grid))
    reference_map = bundle["suite_medians"]

    direction_map = metadata.set_index(
        "suite"
    )["direction"].to_dict()

    if direction_map != bundle["direction_map"]:
        raise ValueError("Direction metadata mismatch.")

    training_medians = (
        train.groupby("suite")["ml_target"]
        .median()
    )

    for suite, median in training_medians.items():

        if suite not in reference_map:
            raise ValueError(f"Missing reference: {suite}")

        if not np.isclose(
            median,
            reference_map[suite]
        ):
            raise ValueError(
                f"Training reference mismatch: {suite}"
            )

    prediction_grid["reference_target"] = (
        prediction_grid["suite"]
        .map(reference_map)
    )

    if prediction_grid["reference_target"].isna().any():
        raise ValueError("Missing benchmark reference.")
    X = prediction_grid[features].copy()

    centered_predictions = pipeline.predict(X)

    prediction_grid["predicted_target"] = (
        centered_predictions
        + prediction_grid["reference_target"]
    )

    signs = np.where(
        prediction_grid["direction"] == "HIGHER",
        1.0,
        -1.0
    )

    prediction_grid["predicted_performance"] = np.exp(
        prediction_grid["predicted_target"] * signs
    )

    prediction_grid["reference_performance"] = np.exp(
        prediction_grid["reference_target"] * signs
    )

    if not np.isfinite(
        prediction_grid["predicted_performance"]
    ).all():
        raise ValueError("Invalid benchmark predictions.")

    if (
        prediction_grid["predicted_performance"] <= 0
    ).any():
        raise ValueError("Non-positive benchmark predictions.")

    print("MODEL PREDICTIONS")

    print("Predictions generated:", len(prediction_grid))
    print("Model retrained: NO")
    observed = data[
        ["cpu_key", "suite", "performance", "ml_target"]
    ].rename(columns={
        "performance": "observed_performance",
        "ml_target": "observed_target"
    })

    prediction_grid = prediction_grid.merge(
        observed,
        on=["cpu_key", "suite"],
        how="left",
        validate="one_to_one"
    )

    prediction_grid["has_observed_result"] = (
        prediction_grid["observed_performance"]
        .notna()
    )

    prediction_grid["result_availability"] = np.where(
        prediction_grid["has_observed_result"],
        "Historical observation available",
        "Prediction only"
    )

    observed_count = int(
        prediction_grid["has_observed_result"].sum()
    )

    if observed_count != len(data):
        raise ValueError("Observed record coverage mismatch.")

    print("OBSERVATION COVERAGE")

    print("Historical observations:", observed_count)

    print(
        "Previously unobserved combinations:",
        len(prediction_grid) - observed_count
    )
    prediction_grid["predicted_relative_log"] = (
        prediction_grid["predicted_target"]
        - prediction_grid["reference_target"]
    )

    prediction_grid["predicted_score"] = (
        100 * np.exp(
            prediction_grid["predicted_relative_log"]
        )
    )

    prediction_grid["observed_score"] = (
        100 * np.exp(
            prediction_grid["observed_target"]
            - prediction_grid["reference_target"]
        )
    )

    if not np.isfinite(
        prediction_grid["predicted_score"]
    ).all():
        raise ValueError("Invalid normalized scores.")

    if (prediction_grid["predicted_score"] <= 0).any():
        raise ValueError("Non-positive normalized scores.")

    print("NORMALIZED BENCHMARK SCORES")

    print(
        prediction_grid.groupby("suite")[
            "predicted_score"
        ].agg(
            ["min", "median", "max"]
        ).round(2).to_string()
    )
    prediction_grid = prediction_grid.sort_values(
        ["suite", "predicted_score", "cpu_key"],
        ascending=[True, False, True]
    ).reset_index(drop=True)

    prediction_grid["benchmark_rank"] = (
        prediction_grid.groupby("suite")
        .cumcount() + 1
    )

    prediction_grid["benchmark_score_rank"] = (
        prediction_grid.groupby("suite")[
            "predicted_score"
        ].rank(
            ascending=False,
            method="min"
        ).astype(int)
    )

    workload_scores = (
        prediction_grid.groupby(
            ["cpu_key", "category"]
        ).agg(
            mean_relative_log=(
                "predicted_relative_log", "mean"
            ),
            benchmark_count=("suite", "size"),
            observed_benchmark_count=(
                "has_observed_result", "sum"
            )
        ).reset_index()
    )

    workload_scores["workload_score"] = (
        100 * np.exp(
            workload_scores["mean_relative_log"]
        )
    )

    workload_scores["observed_coverage_percent"] = (
        workload_scores["observed_benchmark_count"]
        / workload_scores["benchmark_count"]
    ) * 100

    workload_scores = workload_scores.merge(
        cpu_catalog,
        on="cpu_key",
        how="left",
        validate="many_to_one"
    )

    expected_workloads = (
        len(cpu_catalog)
        * metadata["category"].nunique()
    )

    if len(workload_scores) != expected_workloads:
        raise ValueError("Workload coverage mismatch.")

    expected_suite_counts = (
        metadata.groupby("category")["suite"]
        .nunique()
    )

    expected_counts = workload_scores[
        "category"
    ].map(expected_suite_counts)

    if not (
        workload_scores["benchmark_count"]
        == expected_counts
    ).all():
        raise ValueError("Incomplete workload benchmarks.")
    workload_scores = workload_scores.sort_values(
        ["category", "workload_score", "cpu_key"],
        ascending=[True, False, True]
    ).reset_index(drop=True)

    workload_scores["workload_rank"] = (
        workload_scores.groupby("category")
        .cumcount() + 1
    )

    workload_scores["workload_score_rank"] = (
        workload_scores.groupby("category")[
            "workload_score"
        ].rank(
            ascending=False,
            method="min"
        ).astype(int)
    )

    workload_scores["manufacturer_rank"] = (
        workload_scores.groupby(
            ["category", "manufacturer"]
        ).cumcount() + 1
    )

    print("WORKLOAD SCORES")

    print("Workload records:", len(workload_scores))

    print(
        workload_scores.groupby("category")[
            "workload_score"
        ].agg(
            ["min", "median", "max"]
        ).round(2).to_string()
    )
    overall_scores = (
        workload_scores.groupby("cpu_key")
        .agg(
            mean_workload_log=(
                "mean_relative_log", "mean"
            ),
            workload_count=("category", "size"),
            benchmark_count=("benchmark_count", "sum"),
            observed_benchmark_count=(
                "observed_benchmark_count", "sum"
            )
        ).reset_index()
    )

    overall_scores["overall_score"] = (
        100 * np.exp(
            overall_scores["mean_workload_log"]
        )
    )

    overall_scores["observed_coverage_percent"] = (
        overall_scores["observed_benchmark_count"]
        / overall_scores["benchmark_count"]
    ) * 100

    overall_scores = overall_scores.merge(
        cpu_catalog,
        on="cpu_key",
        validate="one_to_one"
    )

    overall_scores = overall_scores.sort_values(
        ["overall_score", "cpu_key"],
        ascending=[False, True]
    ).reset_index(drop=True)

    overall_scores["overall_rank"] = (
        np.arange(len(overall_scores)) + 1
    )

    overall_scores["overall_score_rank"] = (
        overall_scores["overall_score"]
        .rank(
            ascending=False,
            method="min"
        ).astype(int)
    )

    overall_scores["manufacturer_rank"] = (
        overall_scores.groupby("manufacturer")
        .cumcount() + 1
    )
    recommendation_columns = [
        "cpu_key",
        "spec_name",
        "manufacturer",
        "cores",
        "threads",
        "base_clock_ghz",
        "boost_clock_ghz",
        "reported_tdp_w",
        "boost_clock_status",
        "model_split",
        "category",
        "score",
        "rank",
        "manufacturer_rank",
        "benchmark_count",
        "observed_benchmark_count",
        "observed_coverage_percent"
    ]

    workload_recommendations = workload_scores.rename(
        columns={
            "workload_score": "score",
            "workload_rank": "rank"
        }
    )

    overall_recommendations = overall_scores.rename(
        columns={
            "overall_score": "score",
            "overall_rank": "rank"
        }
    )

    overall_recommendations["category"] = "Overall"

    recommendations = pd.concat(
        [
            workload_recommendations[
                recommendation_columns
            ],
            overall_recommendations[
                recommendation_columns
            ]
        ],
        ignore_index=True
    )

    recommendations["score_source"] = (
        "Gradient Boosting prediction"
    )

    recommendations["benchmark_data_scope"] = (
        "Historical benchmark dataset"
    )

    if recommendations.duplicated(
        ["cpu_key", "category"]
    ).any():
        raise ValueError("Duplicate recommendation records.")

    categories = sorted(
        metadata["category"].unique()
    ) + ["Overall"]

    top_recommendations = []

    display_columns = [
        "recommendation_rank",
        "spec_name",
        "manufacturer",
        "score",
        "reported_tdp_w",
        "observed_coverage_percent"
    ]

    print("TOP 3 CPUs BY WORKLOAD")

    for category in categories:

        top = recommend_cpus(
            recommendations,
            workload=category,
            top_n=3
        )

        top_recommendations.append(top)

        print(f"\n--- {category.upper()} ---")

        print(
            top[display_columns]
            .round(2)
            .to_string(index=False)
        )

    top_recommendations = pd.concat(
        top_recommendations,
        ignore_index=True
    )
    manufacturer_comparison = []

    print( "AMD VS INTEL")

    for category in categories:

        amd = recommend_cpus(
            recommendations,
            workload=category,
            manufacturer="AMD",
            top_n=1
        )

        intel = recommend_cpus(
            recommendations,
            workload=category,
            manufacturer="Intel",
            top_n=1
        )

        if amd.empty or intel.empty:
            continue

        amd = amd.iloc[0]
        intel = intel.iloc[0]

        amd_score = float(amd["score"])
        intel_score = float(intel["score"])

        if np.isclose(amd_score, intel_score):

            winner = "Tie"
            advantage = 0.0

        elif amd_score > intel_score:

            winner = "AMD"

            advantage = (
                amd_score / intel_score - 1
            ) * 100

        else:

            winner = "Intel"

            advantage = (
                intel_score / amd_score - 1
            ) * 100

        manufacturer_comparison.append({
            "category": category,
            "best_amd_cpu": amd["spec_name"],
            "best_amd_cpu_key": amd["cpu_key"],
            "amd_score": amd_score,
            "best_intel_cpu": intel["spec_name"],
            "best_intel_cpu_key": intel["cpu_key"],
            "intel_score": intel_score,
            "predicted_winner": winner,
            "score_advantage_percent": advantage
        })

    manufacturer_comparison = pd.DataFrame(
        manufacturer_comparison
    )

    print(
        manufacturer_comparison.round(2)
        .to_string(index=False)
    )

    reference_table = benchmark_catalog.copy()

    reference_table["reference_target"] = (
        reference_table["suite"].map(reference_map)
    )

    reference_signs = np.where(
        reference_table["direction"] == "HIGHER",
        1.0,
        -1.0
    )

    reference_table["reference_performance"] = np.exp(
        reference_table["reference_target"]
        * reference_signs
    )

    reference_table["reference_score"] = 100.0

    reference_table["reference_source"] = (
        "Training median direction-adjusted log target"
    )
    if len(overall_scores) != len(cpu_catalog):
        raise ValueError("Overall ranking coverage mismatch.")

    if len(recommendations) != (
        len(cpu_catalog) * len(categories)
    ):
        raise ValueError("Recommendation count mismatch.")

    if len(top_recommendations) != (
        3 * len(categories)
    ):
        raise ValueError("Top-3 coverage mismatch.")

    if not np.isfinite(
        recommendations["score"]
    ).all():
        raise ValueError("Invalid recommendation scores.")

    output_files = {
        "recommendation_cpu_catalog.csv":
            cpu_catalog,

        "recommendation_benchmark_predictions.csv":
            prediction_grid,

        "recommendation_benchmark_references.csv":
            reference_table,

        "recommendation_workload_scores.csv":
            workload_scores,

        "recommendation_overall_scores.csv":
            overall_scores,

        "recommendation_rankings.csv":
            recommendations,

        "recommendation_top3.csv":
            top_recommendations,

        "recommendation_amd_vs_intel.csv":
            manufacturer_comparison
    }

    for filename, dataframe in output_files.items():

        dataframe.to_csv(
            results / filename,
            index=False
        )
    sns.set_theme(style="whitegrid")

    plt.rcParams["figure.dpi"] = 120

    plot_data = overall_scores.head(10).sort_values(
        "overall_score"
    )

    colors = [
        "#C94C4C" if brand == "AMD" else "#4682B4"
        for brand in plot_data["manufacturer"]
    ]

    fig, ax = plt.subplots(figsize=(12, 7))

    bars = ax.barh(
        plot_data["spec_name"],
        plot_data["overall_score"],
        color=colors
    )

    ax.bar_label(
        bars,
        fmt="%.1f",
        padding=4
    )

    ax.set_xlim(
        0,
        plot_data["overall_score"].max() * 1.2
    )

    ax.axvline(
        100,
        color="black",
        linestyle="--",
        label="Training reference"
    )

    ax.set_xlabel("Predicted overall performance score")
    ax.set_title("CPUWise - Top 10 Overall CPUs")
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        figures / "recommendation_overall_top10.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)
    plot_data = top_recommendations[
        top_recommendations["category"] != "Overall"
    ].copy()

    plot_data["cpu_label"] = (
        plot_data["spec_name"]
        + " | "
        + plot_data["manufacturer"]
    )

    fig, axes = plt.subplots(
        3, 2,
        figsize=(15, 13)
    )

    axes = axes.flatten()

    workload_categories = sorted(
        metadata["category"].unique()
    )

    for ax, category in zip(
        axes,
        workload_categories
    ):

        group = plot_data[
            plot_data["category"] == category
        ].sort_values("score")

        colors = [
            "#C94C4C" if brand == "AMD" else "#4682B4"
            for brand in group["manufacturer"]
        ]

        bars = ax.barh(
            group["cpu_label"],
            group["score"],
            color=colors
        )

        ax.bar_label(
            bars,
            fmt="%.1f",
            padding=3
        )

        ax.set_xlim(
            0,
            group["score"].max() * 1.2
        )

        ax.set_title(category)
        ax.set_xlabel("Predicted workload score")

    for ax in axes[len(workload_categories):]:
        ax.axis("off")

    fig.suptitle(
        "CPUWise - Top 3 CPUs for Each Workload",
        fontsize=16
    )

    fig.tight_layout()

    fig.savefig(
        figures / "recommendation_workload_top3.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    comparison_long = manufacturer_comparison.melt(
        id_vars="category",
        value_vars=["amd_score", "intel_score"],
        var_name="manufacturer",
        value_name="score"
    )

    comparison_long["manufacturer"] = (
        comparison_long["manufacturer"].replace({
            "amd_score": "AMD",
            "intel_score": "Intel"
        })
    )

    fig, ax = plt.subplots(figsize=(12, 6))

    sns.barplot(
        data=comparison_long,
        x="category",
        y="score",
        hue="manufacturer",
        palette={
            "AMD": "#C94C4C",
            "Intel": "#4682B4"
        },
        ax=ax
    )

    ax.set_title(
        "CPUWise - Best AMD vs Best Intel by Workload"
    )

    ax.set_ylabel("Predicted performance score")
    ax.set_xlabel("Workload")

    fig.tight_layout()

    fig.savefig(
        figures / "recommendation_amd_vs_intel.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)
    top10_keys = overall_scores.head(10)[
        "cpu_key"
    ].tolist()

    heatmap_data = workload_scores[
        workload_scores["cpu_key"].isin(top10_keys)
    ].pivot(
        index="cpu_key",
        columns="category",
        values="workload_score"
    )

    heatmap_data = heatmap_data.reindex(
        top10_keys
    )

    fig, ax = plt.subplots(figsize=(11, 8))

    sns.heatmap(
        heatmap_data,
        annot=True,
        fmt=".1f",
        cmap="YlGnBu",
        linewidths=0.5,
        cbar_kws={
            "label": "Predicted workload score"
        },
        ax=ax
    )

    ax.set_title(
        "CPUWise - Workload Profiles of Top 10 CPUs"
    )

    ax.set_xlabel("Workload")
    ax.set_ylabel("CPU")

    fig.tight_layout()

    fig.savefig(
        figures / "recommendation_workload_heatmap.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("SUCCESS")

    print("Model:", bundle["model_name"])
    print("Unique CPUs:", len(cpu_catalog))
    print("Benchmark suites:", len(benchmark_catalog))
    print("Benchmark predictions:", len(prediction_grid))
    print("Historical observations:", observed_count)

    print(
        "Prediction-only combinations:",
        len(prediction_grid) - observed_count
    )

    print("Workload score records:", len(workload_scores))
    print("Overall score records:", len(overall_scores))
    print("Recommendation records:", len(recommendations))
    print("Top-3 recommendation records:", len(top_recommendations))
    print("AMD vs Intel comparisons:", len(manufacturer_comparison))
    print("Missing recommendation scores:", recommendations["score"].isna().sum())

    print("CSV files generated:", len(output_files))
    print("Visualizations generated: 4")
    print("Model retrained: NO")
    print("Model modified: NO")

    print("Results saved:", results)
    print("Figures saved:", figures)

    return recommendations


def validate_rankings(frame):
    """Fail clearly if the cached or regenerated ranking table is invalid."""
    required = {
        "cpu_key", "spec_name", "manufacturer", "cores", "threads",
        "base_clock_ghz", "boost_clock_ghz", "reported_tdp_w",
        "boost_clock_status", "model_split", "category", "score",
        "rank", "manufacturer_rank", "benchmark_count",
        "observed_benchmark_count", "observed_coverage_percent",
        "score_source", "benchmark_data_scope"
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Ranking table is missing columns: {sorted(missing)}")

    frame = frame.copy()
    if frame.empty or frame.duplicated(["cpu_key", "category"]).any():
        raise ValueError("Ranking table is empty or has duplicate CPU/workload keys.")
    for column in required - {"boost_clock_ghz"}:
        if frame[column].isna().any():
            raise ValueError(f"Unexpected missing values in {column}.")

    if set(frame["category"]) != set(WORKLOAD_LABELS):
        raise ValueError("Ranking table does not contain all six expected categories.")
    if not frame["manufacturer"].isin(["AMD", "Intel"]).all():
        raise ValueError("Ranking table contains an unexpected manufacturer.")
    cpu_keys = set(frame["cpu_key"])
    if any(set(group["cpu_key"]) != cpu_keys
           for _, group in frame.groupby("category")):
        raise ValueError("Incomplete CPU/workload ranking grid.")

    for column in ["score", "reported_tdp_w", "cores", "threads",
                   "base_clock_ghz", "benchmark_count", "observed_benchmark_count",
                   "observed_coverage_percent", "boost_clock_ghz"]:
        frame[column] = pd.to_numeric(frame[column], errors="raise")
        values = frame[column].dropna()
        if not np.isfinite(values).all():
            raise ValueError(f"Invalid numeric values in {column}.")
    for column in ["score", "reported_tdp_w", "cores", "threads",
                   "base_clock_ghz", "benchmark_count"]:
        if (frame[column] <= 0).any():
            raise ValueError(f"Non-positive values in {column}.")
    for column in ["cores", "threads", "benchmark_count", "observed_benchmark_count"]:
        if not np.equal(frame[column], np.floor(frame[column])).all():
            raise ValueError(f"Non-integer values in {column}.")
    if not frame["observed_coverage_percent"].between(0, 100).all():
        raise ValueError("Invalid historical coverage percentage.")
    if not frame["observed_benchmark_count"].ge(0).all() or not (
        frame["observed_benchmark_count"] <= frame["benchmark_count"]
    ).all():
        raise ValueError("Invalid historical observation counts.")
    expected_coverage = (
        100 * frame["observed_benchmark_count"] / frame["benchmark_count"]
    )
    if not np.allclose(frame["observed_coverage_percent"], expected_coverage,
                       rtol=1e-6, atol=1e-6):
        raise ValueError("Historical coverage does not match observation counts.")
    return frame


def get_menu_choice(prompt, options):
    while True:
        choice = input(prompt).strip().lower()
        if choice in options:
            return options[choice]
        print("Invalid choice. Please select a valid option.")


def get_tdp_limit():
    while True:
        value = input(
            "Maximum reported TDP in watts (Enter = no limit): "
        ).strip()
        if not value:
            return None
        try:
            tdp = float(value)
            if np.isfinite(tdp) and tdp > 0:
                return tdp
        except ValueError:
            pass
        print("Enter a positive finite number, or leave it blank.")


def get_recommendation_count(max_cpus):
    default = min(3, max_cpus)
    while True:
        value = input(
            f"Number of recommendations (1-{max_cpus}, Enter = {default} default_value): "
        ).strip()
        if not value:
            return default
        try:
            count = int(value)
            if 1 <= count <= max_cpus:
                return count
        except ValueError:
            pass
        print(f"Enter a whole number between 1 and {max_cpus}.")


def save_user_results(result, workload, manufacturer, max_tdp, top_n):
    """Store the most recent completed request, even when no CPUs match."""
    user_results = result.copy()
    user_results["user_workload"] = workload
    user_results["user_manufacturer_preference"] = manufacturer
    user_results["user_maximum_tdp"] = max_tdp
    user_results["user_requested_recommendations"] = top_n
    USER_RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    temporary = USER_RESULTS_FILE.with_suffix(".csv.tmp")
    user_results.to_csv(temporary, index=False, encoding="utf-8-sig")
    temporary.replace(USER_RESULTS_FILE)
    print(f"Latest recommendation results saved: {USER_RESULTS_FILE}")


def interactive_recommendation(recommendations):
    workload_options = {
        str(i): category
        for i, category in enumerate(WORKLOAD_LABELS, start=1)
    }
    manufacturer_options = {"1": "Any", "2": "AMD", "3": "Intel"}
    max_cpus = recommendations["cpu_key"].nunique()

    while True:
        print("\n========== CPUWISE RECOMMENDATION SYSTEM ==========")
        print(f"Available historical CPU candidates: {max_cpus}")
        print("\nSelect your primary workload:")
        for option, category in workload_options.items():
            print(f"{option}. {WORKLOAD_LABELS[category]}")
        workload = get_menu_choice("Enter your choice (1-6): ", workload_options)

        print("\nSelect your preferred manufacturer:")
        for option, manufacturer_name in manufacturer_options.items():
            print(f"{option}. {manufacturer_name}")
        manufacturer = get_menu_choice(
            "Enter your choice (1-3): ", manufacturer_options
        )
        max_tdp = get_tdp_limit()
        top_n = get_recommendation_count(max_cpus)

        result = recommend_cpus(
            recommendations, workload=workload, manufacturer=manufacturer,
            max_tdp=max_tdp, top_n=top_n
        )

        print("\n========== YOUR PREFERENCES ==========")
        print("Workload:", WORKLOAD_LABELS[workload])
        print("Manufacturer:", manufacturer)
        print("Maximum reported TDP:",
              f"{max_tdp:g} W" if max_tdp is not None else "No limit")
        print("Requested recommendations:", top_n)

        if result.empty:
            print("\nNo processors match your requirements.")
            print("Try a higher TDP limit or another manufacturer.")
        else:
            print("\n========== RECOMMENDED CPUs ==========")
            print("Recommendations returned:", len(result))
            if len(result) < top_n:
                print("Fewer processors match your constraints than requested.")

            for _, cpu in result.iterrows():
                print("\n" + "-" * 55)
                print(f"Rank: {int(cpu['recommendation_rank'])}")
                print(f"Processor: {cpu['spec_name']}")
                print(f"Manufacturer: {cpu['manufacturer']}")
                print(f"Cores: {int(cpu['cores'])}")
                print(f"Threads: {int(cpu['threads'])}")
                print(f"Base clock: {cpu['base_clock_ghz']:.2f} GHz")
                boost = cpu["boost_clock_ghz"]
                if pd.isna(boost):
                    print("Boost clock: Unavailable in source data (model imputed)")
                else:
                    print(f"Boost clock: {boost:.2f} GHz")
                print(f"Reported TDP: {cpu['reported_tdp_w']:g} W")
                print(f"Predicted score: {cpu['score']:.2f}")
                print(
                    f"Historical benchmark coverage: "
                    f"{cpu['observed_coverage_percent']:.2f}% "
                    f"({int(cpu['observed_benchmark_count'])}/"
                    f"{int(cpu['benchmark_count'])})"
                )
                print(f"Model split: {cpu['model_split']}")
                print(f"Score source: {cpu['score_source']}")

            best = result.iloc[0]
            print("\n========== HIGHEST-RANKED CANDIDATE ==========")
            print("Processor:", best["spec_name"])
            print(f"Predicted score: {best['score']:.2f}")
            print("Reason: Highest predicted score among eligible candidates.")
            if len(result) > 1 and np.isclose(best["score"], result.iloc[1]["score"],
                                              rtol=1e-10, atol=1e-10):
                print("Note: Top displayed scores are tied or nearly tied.")

        save_user_results(result, workload, manufacturer, max_tdp, top_n)

        if workload in ("Development", "Overall"):
            print("This workload's ranking was not independently validated under our test criteria.")
        else:
            print("Ranking validation applies only to eligible complete-coverage held-out CPUs.")

        if not get_menu_choice(
            "\nGenerate another recommendation? (y/n): ", {"y": True, "n": False}
        ):
            print("\nThank you")
            break


def main():
    parser = argparse.ArgumentParser(description="CPUWise recommendation engine")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--rebuild", action="store_true",
                       help="Regenerate analytical tables, then prompt for preferences.")
    modes.add_argument("--build-only", action="store_true",
                       help="Regenerate analytical tables without interactive prompts.")
    args = parser.parse_args()

    if args.rebuild or args.build_only or not RANKINGS_FILE.is_file():
        print("Building rankings using the frozen model...")
        recommendations = validate_rankings(build_recommendation_data())
    else:
        print("Loading previously generated ML rankings:", RANKINGS_FILE)
        recommendations = validate_rankings(pd.read_csv(RANKINGS_FILE))

    if not args.build_only:
        interactive_recommendation(recommendations)


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("\nRecommendation session closed.")
    except (OSError, ValueError, KeyError) as exc:
        raise SystemExit(f"CPUWise error: {exc}") from exc
