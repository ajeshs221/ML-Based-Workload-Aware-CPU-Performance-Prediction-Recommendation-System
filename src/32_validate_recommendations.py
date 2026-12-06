from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, kendalltau
import matplotlib.pyplot as plt
import seaborn as sns
root = Path(__file__).resolve().parents[1]
processed = root / "data" / "processed"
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

predictions = pd.read_csv(
    results / "recommendation_benchmark_predictions.csv"
)

train_cpus = set(train["cpu_key"])
test_cpus = set(test["cpu_key"])

print("DATA SUMMARY")

print("Training CPUs:", len(train_cpus))
print("Held-out CPUs:", len(test_cpus))
print("Held-out observations:", len(test))
print("Benchmark suites:", metadata["suite"].nunique())
print("Workload categories:", metadata["category"].nunique())
if train_cpus & test_cpus:
    raise ValueError("Training and testing CPU overlap.")

if test.duplicated(["cpu_key", "suite"]).any():
    raise ValueError("Duplicate test observations.")

if predictions.duplicated(
    ["cpu_key", "suite"]
).any():
    raise ValueError("Duplicate prediction records.")

if metadata["suite"].duplicated().any():
    raise ValueError("Duplicate benchmark metadata.")
heldout = predictions[
    predictions["cpu_key"].isin(test_cpus)
].copy()

expected_predictions = (
    len(test_cpus) * metadata["suite"].nunique()
)

if len(heldout) != expected_predictions:
    raise ValueError(
        "Incomplete held-out prediction grid."
    )
heldout = heldout.drop(
    columns=[
        "observed_target",
        "observed_performance",
        "observed_score",
        "has_observed_result"
    ],
    errors="ignore"
)

actual = test[
    [
        "cpu_key",
        "suite",
        "ml_target",
        "performance"
    ]
].rename(columns={
    "ml_target": "actual_target",
    "performance": "actual_performance"
})

heldout = heldout.merge(
    actual,
    on=["cpu_key", "suite"],
    how="left",
    validate="one_to_one"
)

heldout["has_actual_result"] = (
    heldout["actual_target"].notna()
)

if heldout["has_actual_result"].sum() != len(test):
    raise ValueError(
        "Held-out observation coverage mismatch."
    )

print("HELD-OUT PREDICTION GRID")

print("Held-out CPU-benchmark combinations:", len(heldout))

print(
    "Actual observations:",
    heldout["has_actual_result"].sum()
)

print(
    "Missing actual observations:",
    (~heldout["has_actual_result"]).sum()
)

reference_map = (
    train.groupby("suite")["ml_target"]
    .median()
    .to_dict()
)

expected_references = (
    heldout["suite"].map(reference_map)
)

if not np.allclose(
    heldout["reference_target"],
    expected_references
):
    raise ValueError(
        "Training reference mismatch."
    )
heldout["actual_relative_log"] = (
    heldout["actual_target"]
    - heldout["reference_target"]
)

heldout["predicted_relative_log"] = (
    heldout["predicted_target"]
    - heldout["reference_target"]
)

heldout["actual_score"] = (
    100 * np.exp(
        heldout["actual_relative_log"]
    )
)

heldout["predicted_score"] = (
    100 * np.exp(
        heldout["predicted_relative_log"]
    )
)

if not np.isfinite(
    heldout["predicted_score"]
).all():
    raise ValueError("Invalid predicted scores.")

observed_scores = heldout.loc[
    heldout["has_actual_result"],
    "actual_score"
]

if not np.isfinite(observed_scores).all():
    raise ValueError("Invalid actual scores.")

if (observed_scores <= 0).any():
    raise ValueError("Non-positive actual scores.")

coverage = (
    heldout.groupby(
        ["cpu_key", "category"]
    ).agg(
        required_benchmarks=("suite", "size"),
        available_benchmarks=(
            "has_actual_result", "sum"
        )
    ).reset_index()
)

coverage["coverage_percent"] = (
    coverage["available_benchmarks"]
    / coverage["required_benchmarks"]
) * 100

coverage["complete_coverage"] = (
    coverage["available_benchmarks"]
    == coverage["required_benchmarks"]
)

coverage_summary = (
    coverage.groupby("category")
    .agg(
        total_test_cpus=("cpu_key", "nunique"),
        complete_cpus=("complete_coverage", "sum")
    ).reset_index()
)

coverage_summary["excluded_cpus"] = (
    coverage_summary["total_test_cpus"]
    - coverage_summary["complete_cpus"]
)

print("WORKLOAD COVERAGE")

print(
    coverage_summary.to_string(index=False)
)

workload_scores = (
    heldout.groupby(
        ["cpu_key", "category"]
    ).agg(
        actual_mean_log=(
            "actual_relative_log", "mean"
        ),
        predicted_mean_log=(
            "predicted_relative_log", "mean"
        ),
        benchmark_count=("suite", "size"),
        actual_benchmark_count=(
            "has_actual_result", "sum"
        )
    ).reset_index()
)
workload_scores = workload_scores[
    workload_scores["benchmark_count"]
    == workload_scores["actual_benchmark_count"]
].copy()

workload_scores["actual_score"] = (
    100 * np.exp(
        workload_scores["actual_mean_log"]
    )
)

workload_scores["predicted_score"] = (
    100 * np.exp(
        workload_scores["predicted_mean_log"]
    )
)

cpu_catalog = heldout[
    [
        "cpu_key",
        "spec_name",
        "manufacturer",
        "reported_tdp_w",
        "boost_clock_status"
    ]
].drop_duplicates("cpu_key")

workload_scores = workload_scores.merge(
    cpu_catalog,
    on="cpu_key",
    validate="many_to_one"
)

print("COMPLETE WORKLOAD SCORES")

print(
    workload_scores.groupby("category")
    .size()
    .rename("eligible_cpus")
    .to_string()
)
required_categories = (
    metadata["category"].nunique()
)

overall_scores = (
    workload_scores.groupby("cpu_key")
    .agg(
        actual_mean_log=(
            "actual_mean_log", "mean"
        ),
        predicted_mean_log=(
            "predicted_mean_log", "mean"
        ),
        workload_count=("category", "nunique"),
        benchmark_count=("benchmark_count", "sum"),
        actual_benchmark_count=(
            "actual_benchmark_count", "sum"
        )
    ).reset_index()
)

overall_scores = overall_scores[
    overall_scores["workload_count"]
    == required_categories
].copy()

overall_scores["actual_score"] = (
    100 * np.exp(
        overall_scores["actual_mean_log"]
    )
)

overall_scores["predicted_score"] = (
    100 * np.exp(
        overall_scores["predicted_mean_log"]
    )
)

overall_scores["category"] = "Overall"

overall_scores = overall_scores.merge(
    cpu_catalog,
    on="cpu_key",
    validate="one_to_one"
)

print("OVERALL COVERAGE")

print(
    "CPUs with all benchmark observations:",
    len(overall_scores)
)
score_columns = [
    "cpu_key",
    "spec_name",
    "manufacturer",
    "reported_tdp_w",
    "boost_clock_status",
    "category",
    "actual_score",
    "predicted_score",
    "benchmark_count"
]

validation_scores = pd.concat(
    [
        workload_scores[score_columns],
        overall_scores[score_columns]
    ],
    ignore_index=True
)

validation_scores["absolute_percentage_error"] = (
    np.abs(
        validation_scores["actual_score"]
        - validation_scores["predicted_score"]
    )
    / validation_scores["actual_score"]
) * 100

validation_scores["actual_rank"] = (
    validation_scores.groupby("category")[
        "actual_score"
    ].rank(
        ascending=False,
        method="min"
    ).astype(int)
)

validation_scores["predicted_rank"] = (
    validation_scores.groupby("category")[
        "predicted_score"
    ].rank(
        ascending=False,
        method="min"
    ).astype(int)
)

validation_scores["rank_difference"] = (
    validation_scores["predicted_rank"]
    - validation_scores["actual_rank"]
)

validation_scores["absolute_rank_error"] = (
    validation_scores["rank_difference"].abs()
)
MIN_CANDIDATES = 5

def evaluate_ranking(group, category):

    n = len(group)

    result = {
        "category": category,
        "eligible_cpus": n,
        "ranking_eligible": n >= MIN_CANDIDATES,
        "ranking_defined": False,
        "spearman_correlation": np.nan,
        "kendall_tau": np.nan,
        "top1_hit": np.nan,
        "top3_hit": np.nan,
        "top3_overlap_percent": np.nan,
        "recommendation_regret_percent": np.nan,
        "mean_absolute_rank_error": np.nan,
        "workload_MAPE_percent": np.nan,
        "actual_best_cpu": None,
        "predicted_best_cpu": None,
        "actual_best_score": np.nan,
        "recommended_cpu_actual_score": np.nan
    }

    if n == 0:
        return result

    result["workload_MAPE_percent"] = (
        group["absolute_percentage_error"].mean()
    )

    if n < MIN_CANDIDATES:
        return result

    if (
        group["actual_score"].nunique() < 2
        or group["predicted_score"].nunique() < 2
    ):
        return result

    result["ranking_defined"] = True

    actual_order = group.sort_values(
        ["actual_score", "cpu_key"],
        ascending=[False, True]
    )

    predicted_order = group.sort_values(
        ["predicted_score", "cpu_key"],
        ascending=[False, True]
    )

    actual_best = actual_order.iloc[0]
    predicted_best = predicted_order.iloc[0]

    actual_winner_keys = set(
        group.loc[
            np.isclose(
                group["actual_score"],
                actual_best["actual_score"],
                rtol=1e-10,
                atol=1e-10
            ),
            "cpu_key"
        ]
    )

    predicted_top3 = set(
        predicted_order.head(3)["cpu_key"]
    )

    actual_top3 = set(
        actual_order.head(3)["cpu_key"]
    )

    spearman = spearmanr(
        group["actual_score"],
        group["predicted_score"]
    ).statistic

    kendall = kendalltau(
        group["actual_score"],
        group["predicted_score"]
    ).statistic

    regret = (
        (
            actual_best["actual_score"]
            - predicted_best["actual_score"]
        )
        / actual_best["actual_score"]
    ) * 100

    result.update({
        "spearman_correlation": spearman,

        "kendall_tau": kendall,

        "top1_hit": int(
            predicted_best["cpu_key"]
            in actual_winner_keys
        ),

        "top3_hit": int(
            bool(
                predicted_top3
                & actual_winner_keys
            )
        ),

        "top3_overlap_percent": (
            len(actual_top3 & predicted_top3)
            / 3 * 100
        ),

        "recommendation_regret_percent": regret,

        "mean_absolute_rank_error": (
            group["absolute_rank_error"].mean()
        ),

        "actual_best_cpu": actual_best["spec_name"],

        "predicted_best_cpu": predicted_best["spec_name"],

        "actual_best_score": actual_best["actual_score"],

        "recommended_cpu_actual_score": (
            predicted_best["actual_score"]
        )
    })

    return result

categories = sorted(
    metadata["category"].unique()
) + ["Overall"]

ranking_results = []

for category in categories:

    group = validation_scores[
        validation_scores["category"] == category
    ].copy()

    ranking_results.append(
        evaluate_ranking(group, category)
    )

ranking_metrics = pd.DataFrame(
    ranking_results
)

print("WORKLOAD RANKING METRICS")

display_columns = [
    "category",
    "eligible_cpus",
    "ranking_eligible",
    "ranking_defined",
    "spearman_correlation",
    "kendall_tau",
    "top1_hit",
    "top3_hit",
    "recommendation_regret_percent",
    "workload_MAPE_percent"
]

print(
    ranking_metrics[display_columns]
    .round(4)
    .to_string(index=False)
)
winner_columns = [
    "category",
    "eligible_cpus",
    "actual_best_cpu",
    "predicted_best_cpu",
    "actual_best_score",
    "recommended_cpu_actual_score",
    "recommendation_regret_percent"
]

winner_comparison = ranking_metrics[
    winner_columns
].copy()

print("ACTUAL VS PREDICTED WINNERS")

print(
    winner_comparison.round(4)
    .to_string(index=False)
)

eligible = ranking_metrics[
    (ranking_metrics["category"] != "Overall")
    & ranking_metrics["ranking_defined"]
].copy()

summary = pd.DataFrame([{
    "total_workloads": required_categories,

    "evaluated_workloads": len(eligible),

    "excluded_workloads": (
        required_categories - len(eligible)
    ),

    "mean_spearman": (
        eligible["spearman_correlation"].mean()
    ),

    "mean_kendall_tau": (
        eligible["kendall_tau"].mean()
    ),

    "top1_hit_rate_percent": (
        eligible["top1_hit"].mean() * 100
    ),

    "top3_hit_rate_percent": (
        eligible["top3_hit"].mean() * 100
    ),

    "mean_top3_overlap_percent": (
        eligible["top3_overlap_percent"].mean()
    ),

    "mean_regret_percent": (
        eligible["recommendation_regret_percent"]
        .mean()
    ),

    "mean_workload_MAPE_percent": (
        eligible["workload_MAPE_percent"].mean()
    )
}])

print("AGGREGATE RECOMMENDATION QUALITY")

print(
    summary.T.round(4).to_string(header=False)
)
excluded = ranking_metrics[
    ~ranking_metrics["ranking_defined"]
]

print("EXCLUDED RANKING CATEGORIES")

if excluded.empty:

    print("None")

else:

    for _, row in excluded.iterrows():

        if not row["ranking_eligible"]:

            reason = (
                f"Fewer than {MIN_CANDIDATES} "
                "complete-coverage CPUs"
            )

        else:

            reason = "Constant actual or predicted scores"

        print(
            f"{row['category']} | "
            f"CPUs: {row['eligible_cpus']} | "
            f"Reason: {reason}"
        )

output_files = {
    "validation_heldout_benchmark_scores.csv":
        heldout,

    "validation_workload_coverage.csv":
        coverage,

    "validation_coverage_summary.csv":
        coverage_summary,

    "validation_workload_rankings.csv":
        validation_scores,

    "validation_ranking_metrics.csv":
        ranking_metrics,

    "validation_winner_comparison.csv":
        winner_comparison,

    "validation_recommendation_summary.csv":
        summary
}

for filename, dataframe in output_files.items():

    dataframe.to_csv(
        results / filename,
        index=False
    )
sns.set_theme(style="whitegrid")

plt.rcParams["figure.dpi"] = 120

figure_count = 0

fig, ax = plt.subplots(figsize=(10, 6))

plot_coverage = coverage_summary.set_index(
    "category"
)[
    ["complete_cpus", "excluded_cpus"]
]

plot_coverage.plot(
    kind="bar",
    stacked=True,
    color=["#4682B4", "#D3D3D3"],
    ax=ax
)

ax.set_title(
    "CPUWise - Held-out Workload Validation Coverage"
)

ax.set_ylabel("Number of held-out CPUs")
ax.set_xlabel("Workload")

ax.tick_params(axis="x", rotation=0)

ax.legend([
    "Complete benchmark coverage",
    "Incomplete benchmark coverage"
])

fig.tight_layout()

fig.savefig(
    figures / "validation_workload_coverage.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

figure_count += 1

ranked = ranking_metrics[
    ranking_metrics["ranking_defined"]
].copy()

if not ranked.empty:

    correlation_long = ranked.melt(
        id_vars="category",
        value_vars=[
            "spearman_correlation",
            "kendall_tau"
        ],
        var_name="metric",
        value_name="correlation"
    )

    correlation_long["metric"] = (
        correlation_long["metric"].replace({
            "spearman_correlation": "Spearman",
            "kendall_tau": "Kendall Tau"
        })
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    sns.barplot(
        data=correlation_long,
        x="category",
        y="correlation",
        hue="metric",
        ax=ax
    )

    ax.set_ylim(-1, 1.05)

    ax.axhline(
        0,
        color="black",
        linewidth=0.8
    )

    ax.set_title(
        "CPUWise - Workload Ranking Agreement"
    )

    ax.set_xlabel("Workload")
    ax.set_ylabel("Rank correlation")

    fig.tight_layout()

    fig.savefig(
        figures / "validation_ranking_correlation.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    figure_count += 1

if not ranked.empty:

    fig, ax = plt.subplots(figsize=(10, 6))

    bars = ax.bar(
        ranked["category"],
        ranked["recommendation_regret_percent"],
        color="#4682B4"
    )

    ax.bar_label(
        bars,
        fmt="%.2f%%",
        padding=4
    )

    ax.set_ylim(
        0,
        max(
            5,
            ranked[
                "recommendation_regret_percent"
            ].max() * 1.25
        )
    )

    ax.set_title(
        "CPUWise - Workload Recommendation Regret"
    )

    ax.set_xlabel("Workload")
    ax.set_ylabel("Performance regret (%)")

    fig.tight_layout()

    fig.savefig(
        figures / "validation_recommendation_regret.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    figure_count += 1
if not validation_scores.empty:

    fig, ax = plt.subplots(figsize=(9, 7))

    sns.scatterplot(
        data=validation_scores,
        x="actual_score",
        y="predicted_score",
        hue="category",
        s=80,
        ax=ax
    )

    lower = min(
        validation_scores["actual_score"].min(),
        validation_scores["predicted_score"].min()
    )

    upper = max(
        validation_scores["actual_score"].max(),
        validation_scores["predicted_score"].max()
    )

    ax.plot(
        [lower, upper],
        [lower, upper],
        linestyle="--",
        color="black",
        label="Perfect prediction"
    )

    ax.set_title(
        "CPUWise - Actual vs Predicted Workload Scores"
    )

    ax.set_xlabel("Actual workload score")
    ax.set_ylabel("Predicted workload score")

    ax.legend()

    fig.tight_layout()

    fig.savefig(
        figures / "validation_actual_vs_predicted.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    figure_count += 1

rank_plot = validation_scores[
    validation_scores["category"].isin(
        ranked["category"]
    )
].copy()

if not rank_plot.empty:

    fig, ax = plt.subplots(figsize=(9, 7))

    sns.scatterplot(
        data=rank_plot,
        x="actual_rank",
        y="predicted_rank",
        hue="category",
        s=90,
        ax=ax
    )

    max_rank = int(
        max(
            rank_plot["actual_rank"].max(),
            rank_plot["predicted_rank"].max()
        )
    )

    ax.plot(
        [1, max_rank],
        [1, max_rank],
        linestyle="--",
        color="black",
        label="Perfect ranking"
    )

    ax.set_xticks(
        range(1, max_rank + 1)
    )

    ax.set_yticks(
        range(1, max_rank + 1)
    )

    ax.set_title(
        "CPUWise - Actual vs Predicted CPU Rankings"
    )

    ax.set_xlabel("Actual CPU rank")
    ax.set_ylabel("Predicted CPU rank")

    ax.legend()

    fig.tight_layout()

    fig.savefig(
        figures / "validation_actual_vs_predicted_rank.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    figure_count += 1

if not set(
    validation_scores["cpu_key"]
).issubset(test_cpus):
    raise ValueError(
        "Non-test CPU found in validation."
    )

if validation_scores.duplicated(
    ["cpu_key", "category"]
).any():
    raise ValueError(
        "Duplicate workload validation records."
    )

if len(ranking_metrics) != len(categories):
    raise ValueError(
        "Missing ranking evaluation categories."
    )
print("SUCCESS")

print("Held-out CPUs:", len(test_cpus))
print("Held-out observations:", len(test))
print("Held-out prediction grid:", len(heldout))

print(
    "Complete workload score records:",
    len(workload_scores)
)

print(
    "Complete overall score records:",
    len(overall_scores)
)

print(
    "Total validation score records:",
    len(validation_scores)
)

print(
    "Workloads eligible for ranking:",
    len(eligible)
)

print(
    "Overall ranking defined:",
    bool(
        ranking_metrics.loc[
            ranking_metrics["category"] == "Overall",
            "ranking_defined"
        ].iloc[0]
    )
)

print("Training CPUs used in ranking evaluation: NO")
print("Model retrained: NO")
print("Model modified: NO")

print("CSV files generated:", len(output_files))
print("Visualizations generated:", figure_count)

print("Results saved:", results)
print("Figures saved:", figures)
