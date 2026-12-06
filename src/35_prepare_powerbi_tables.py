from pathlib import Path
import numpy as np
import pandas as pd
root = Path(__file__).resolve().parents[1]
processed = root / "data" / "processed"
results = root / "results"
powerbi = root / "powerbi"
tables_dir = powerbi / "tables"
audit = powerbi / "audit"

tables_dir.mkdir(parents=True, exist_ok=True)
audit.mkdir(parents=True, exist_ok=True)
CATEGORIES = [
    "Development",
    "Rendering",
    "Scientific",
    "Media",
    "Compression"
]

models = [
    "Gradient Boosting",
    "Random Forest",
    "Ridge Regression",
    "Linear Regression",
    "Median Baseline"
]

PROFILES = [
    "Software Developer",
    "Data Scientist",
    "3D Artist",
    "Content Creator",
    "Compression Intensive",
    "Balanced User"
]

MODEL_ALIASES = {
    "Ridge alpha=1.0": "Ridge Regression",
    "Ridge Regression": "Ridge Regression",
    "Linear Regression": "Linear Regression",
    "Random Forest": "Random Forest",
    "Gradient Boosting": "Gradient Boosting",
    "Median Baseline": "Median Baseline"
}

SELECTED_MODEL = "Gradient Boosting"

tables = {}
table_keys = {}
table_sources = {}
relationship_records = []
def load(filename, folder=results):

    path = folder / filename

    if not path.exists():
        raise FileNotFoundError(
            f"Missing source file: {path}"
        )

    df = pd.read_csv(path)

    if "model" in df.columns:

        df["model"] = (
            df["model"]
            .replace(MODEL_ALIASES)
        )

    return df

def select_columns(df, columns):

    missing = set(columns) - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing columns: {sorted(missing)}"
        )

    return df[columns].copy()

def add_percentage_fractions(df):

    df = df.copy()

    for column in list(df.columns):

        if (
            column.endswith("_percent")
            and pd.api.types.is_numeric_dtype(
                df[column]
            )
        ):

            fraction_name = (
                column.removesuffix("_percent")
                + "_fraction"
            )

            df[fraction_name] = (
                df[column] / 100
            )

    return df


def register(
    name,
    df,
    keys,
    expected_rows,
    source
):

    df = df.copy()

    if len(df) != expected_rows:

        raise ValueError(
            f"{name}: expected {expected_rows} rows, "
            f"found {len(df)}"
        )

    if df.duplicated().any():

        raise ValueError(
            f"{name}: duplicate rows detected."
        )

    if keys:

        if df[keys].isna().any().any():

            raise ValueError(
                f"{name}: missing key values."
            )

        if df.duplicated(keys).any():

            raise ValueError(
                f"{name}: duplicate key values."
            )

    numeric = df.select_dtypes(
        include="number"
    )

    if np.isinf(
        numeric.to_numpy(dtype=float)
    ).any():

        raise ValueError(
            f"{name}: infinite numeric values."
        )

    df = add_percentage_fractions(df)

    tables[name] = df
    table_keys[name] = keys
    table_sources[name] = source

    print(
        f"{name:<34} | "
        f"Rows: {len(df):>5} | "
        f"Columns: {len(df.columns):>3}"
    )


def add_relationship(
    dimension,
    dimension_key,
    fact,
    fact_key=None
):

    if fact_key is None:
        fact_key = dimension_key

    dim = tables[dimension]
    data = tables[fact]

    if dim[dimension_key].isna().any():

        raise ValueError(
            f"{dimension}: missing dimension key."
        )

    if dim[dimension_key].duplicated().any():

        raise ValueError(
            f"{dimension}: non-unique dimension key."
        )

    if data[fact_key].isna().any():

        raise ValueError(
            f"{fact}: missing foreign key."
        )

    unknown = (
        set(data[fact_key])
        - set(dim[dimension_key])
    )

    if unknown:

        raise ValueError(
            f"{fact}.{fact_key}: "
            f"unmatched keys {unknown}"
        )

    relationship_records.append({

        "one_table": dimension,

        "one_column": dimension_key,

        "many_table": fact,

        "many_column": fact_key,

        "cardinality": "One-to-many",

        "cross_filter_direction": "Single",

        "active": True,

        "unmatched_keys": 0
    })

print("DIMENSION tables")
catalog = load(
    "recommendation_cpu_catalog.csv"
)

spec_audit = load(
    "personalized_specification_audit.csv"
)

dim_cpu = catalog.merge(
    spec_audit,
    on="cpu_key",
    how="left",
    validate="one_to_one"
)

if dim_cpu["specification_status"].isna().any():

    raise ValueError(
        "Missing CPU specification audit."
    )

dim_cpu["cpu_short_name"] = (
    dim_cpu["spec_name"]
    .str.replace("™", "", regex=False)
    .str.replace("®", "", regex=False)
    .str.replace(
        " Extreme Edition Processor",
        "",
        regex=False
    )
    .str.replace(
        " Processor",
        "",
        regex=False
    )
    .str.strip()
)

dim_cpu["has_missing_boost_clock"] = (
    dim_cpu["boost_clock_ghz"].isna()
)

dim_cpu["tdp_band"] = pd.cut(

    dim_cpu["reported_tdp_w"],

    bins=[
        0, 65, 95, 125, np.inf
    ],

    labels=[
        "Up to 65 W",
        "Above 65 to 95 W",
        "Above 95 to 125 W",
        "Above 125 W"
    ],

    include_lowest=True

).astype(str)

register(
    "DimCPU",
    dim_cpu,
    ["cpu_key"],
    63,
    "CPU catalog + specification audit"
)
metadata = load(
    "benchmark_metadata_final.csv",
    processed
)

references = load(
    "recommendation_benchmark_references.csv"
)

reference_columns = [
    "suite",
    "reference_target",
    "reference_performance",
    "reference_score",
    "reference_source"
]

dim_benchmark = metadata.merge(

    select_columns(
        references,
        reference_columns
    ),

    on="suite",

    how="left",

    validate="one_to_one"
)

if dim_benchmark[
    "reference_target"
].isna().any():

    raise ValueError(
        "Missing benchmark reference."
    )

benchmark_names = {

    "pts-build-gcc": "GCC Compilation",

    "pts-build-linux-kernel":
        "Linux Kernel Build",

    "pts-build-llvm": "LLVM Compilation",

    "pts-c-ray": "C-Ray Rendering",

    "pts-povray": "POV-Ray Rendering",

    "pts-compress-7zip": "7-Zip Compression",

    "pts-compress-pbzip2":
        "Parallel Bzip2 Compression",

    "pts-x264": "H.264 Encoding",

    "pts-x265": "H.265 Encoding",

    "pts-namd": "NAMD Simulation",

    "pts-numpy": "NumPy"
}

dim_benchmark["benchmark_name"] = (
    dim_benchmark["suite"]
    .map(benchmark_names)
)

if dim_benchmark[
    "benchmark_name"
].isna().any():

    raise ValueError(
        "Missing benchmark display name."
    )

dim_benchmark["direction_label"] = (
    dim_benchmark["direction"].map({

        "HIGHER": "Higher is better",

        "LOWER": "Lower is better"
    })
)

if dim_benchmark[
    "direction_label"
].isna().any():

    raise ValueError(
        "Invalid benchmark direction."
    )

register(
    "DimBenchmark",
    dim_benchmark,
    ["suite"],
    11,
    "Final benchmark metadata + references"
)

workload_names = {

    "Development": "Software Development",

    "Rendering": "3D Rendering",

    "Scientific": "Scientific Computing",

    "Media": "Media Processing",

    "Compression": "Data Compression"
}

dim_workload = pd.DataFrame({

    "category": CATEGORIES,

    "workload_name": [
        workload_names[c]
        for c in CATEGORIES
    ],

    "sort_order": range(1, 6)
})

benchmark_counts = (
    metadata.groupby("category")
    .size()
    .rename("benchmark_count")
    .reset_index()
)

dim_workload = dim_workload.merge(
    benchmark_counts,
    on="category",
    validate="one_to_one"
)

register(
    "DimWorkload",
    dim_workload,
    ["category"],
    5,
    "Benchmark metadata"
)

dim_model = pd.DataFrame({

    "model": models,

    "model_type": [
        "Ensemble",
        "Ensemble",
        "Regularized Linear",
        "Linear",
        "Baseline"
    ],

    "is_selected_model": [
        m == SELECTED_MODEL
        for m in models
    ],

    "sort_order": range(1, 6)
})

register(
    "DimModel",
    dim_model,
    ["model"],
    5,
    "Final model selection"
)

dim_profile = pd.DataFrame({

    "profile": PROFILES,

    "sort_order": range(1, 7)
})

register(
    "DimProfile",
    dim_profile,
    ["profile"],
    6,
    "Personalized user profiles"
)

dim_evaluation = pd.DataFrame({

    "evaluation": [
        "Cross-Validation",
        "Held-Out Test"
    ],

    "description": [

        "Five-fold CPU-grouped "
        "out-of-fold evaluation",

        "Evaluation on 13 unseen CPU models"
    ],

    "sort_order": [1, 2]
})

register(
    "DimEvaluation",
    dim_evaluation,
    ["evaluation"],
    2,
    "Model evaluation methodology"
)

dim_scope = pd.DataFrame({

    "category": CATEGORIES + ["Overall"],

    "scope_name": [

        workload_names[c]
        for c in CATEGORIES

    ] + ["Overall Performance"],

    "sort_order": range(1, 7)
})

register(
    "DimRecommendationScope",
    dim_scope,
    ["category"],
    6,
    "Workloads and overall recommendation"
)

print("PERFORMANCE FACT tables")
benchmark_predictions = load(
    "recommendation_benchmark_predictions.csv"
)

fact_benchmark = select_columns(

    benchmark_predictions,

    [
        "cpu_key",
        "suite",
        "predicted_target",
        "predicted_performance",
        "observed_performance",
        "observed_target",
        "has_observed_result",
        "result_availability",
        "predicted_relative_log",
        "predicted_score",
        "observed_score",
        "benchmark_rank",
        "benchmark_score_rank"
    ]
)

fact_benchmark["has_observed_result"] = (
    fact_benchmark["has_observed_result"]
    .astype(str)
    .str.lower()
    .map({
        "true": True,
        "false": False,
        "1": True,
        "0": False
    })
)

if fact_benchmark[
    "has_observed_result"
].isna().any():

    raise ValueError(
        "Invalid observation availability flag."
    )

if not fact_benchmark[
    "has_observed_result"
].equals(
    fact_benchmark[
        "observed_performance"
    ].notna()
):

    raise ValueError(
        "Observation availability mismatch."
    )

observed_count = int(
    fact_benchmark[
        "has_observed_result"
    ].sum()
)

if observed_count != 471:

    raise ValueError(
        "Historical observation count mismatch."
    )

if (
    fact_benchmark["predicted_score"].isna().any()
    or (fact_benchmark["predicted_score"] <= 0).any()
):

    raise ValueError(
        "Invalid predicted benchmark scores."
    )

fact_benchmark["model"] = SELECTED_MODEL

register(
    "FactBenchmarkPerformance",
    fact_benchmark,
    ["cpu_key", "suite"],
    693,
    "Recommendation benchmark predictions"
)
fact_workload = select_columns(

    load(
        "recommendation_workload_scores.csv"
    ),

    [
        "cpu_key",
        "category",
        "mean_relative_log",
        "benchmark_count",
        "observed_benchmark_count",
        "workload_score",
        "observed_coverage_percent",
        "workload_rank",
        "workload_score_rank",
        "manufacturer_rank"
    ]
)

register(
    "FactWorkloadScores",
    fact_workload,
    ["cpu_key", "category"],
    315,
    "Recommendation workload scores"
)
fact_overall = select_columns(

    load(
        "recommendation_overall_scores.csv"
    ),

    [
        "cpu_key",
        "mean_workload_log",
        "workload_count",
        "benchmark_count",
        "observed_benchmark_count",
        "overall_score",
        "observed_coverage_percent",
        "overall_rank",
        "overall_score_rank",
        "manufacturer_rank"
    ]
)

register(
    "FactOverallScores",
    fact_overall,
    ["cpu_key"],
    63,
    "Recommendation overall scores"
)
print("PERSONALIZATION FACT tables")
fact_profile = select_columns(

    load(
        "personalized_profile_rankings.csv"
    ),

    [
        "cpu_key",
        "profile",
        "personalized_score",
        "weighted_historical_coverage_percent",
        "validated_workload_weight_percent",
        "reference_workload_MAPE_percent",
        "reference_MAPE_weight_percent",
        "personalized_rank",
        "tied_score_rank",
        "historical_evidence_status",
        "score_gap_from_best_percent",
        "score_source",
        "validation_scope"
    ]
)

register(
    "FactProfileRankings",
    fact_profile,
    ["cpu_key", "profile"],
    378,
    "Personalized profile rankings"
)
fact_weights = load(
    "personalized_profile_weights.csv"
)

weight_sums = (
    fact_weights.groupby("profile")
    ["weight"].sum()
)

if not np.allclose(weight_sums, 1):

    raise ValueError(
        "Profile weights must sum to one."
    )

register(
    "FactProfileWeights",
    fact_weights,
    ["profile", "category"],
    30,
    "Personalized profile weights"
)
print("ML EVALUATION FACT tables")
prediction_columns = [

    "model",
    "cpu_key",
    "suite",
    "actual_target",
    "predicted_target",
    "actual_performance",
    "predicted_performance",
    "log_error",
    "absolute_log_error",
    "squared_log_error",
    "absolute_percentage_error"
]

oof_source = load(
    "all_models_oof_predictions.csv"
)

test_source = load(
    "all_models_test_predictions.csv"
)

oof = select_columns(
    oof_source,
    prediction_columns + ["fold"]
)

test = select_columns(
    test_source,
    prediction_columns
)

oof["evaluation"] = "Cross-Validation"

test["evaluation"] = "Held-Out Test"
test["fold"] = pd.NA

if set(oof["cpu_key"]).intersection(
    test["cpu_key"]
):

    raise ValueError(
        "CPU leakage between evaluation splits."
    )

fact_evaluation = pd.concat(
    [oof, test],
    ignore_index=True
)

fact_evaluation["fold"] = (
    fact_evaluation["fold"].astype("Int64")
)

fact_evaluation[
    "absolute_percentage_error_fraction"
] = (
    fact_evaluation[
        "absolute_percentage_error"
    ] / 100
)

fact_evaluation[
    "signed_percentage_error"
] = (

    (
        fact_evaluation["predicted_performance"]
        - fact_evaluation["actual_performance"]
    )

    / fact_evaluation["actual_performance"]

    * 100
)

fact_evaluation["prediction_direction"] = (
    np.select(

        [
            fact_evaluation[
                "signed_percentage_error"
            ] > 0,

            fact_evaluation[
                "signed_percentage_error"
            ] < 0
        ],

        [
            "Overestimated raw performance value",
            "Underestimated raw performance value"
        ],

        default="Exact prediction"
    )
)

register(
    "FactEvaluationPredictions",
    fact_evaluation,
    ["evaluation", "model", "cpu_key", "suite"],
    2355,
    "Consolidated OOF and held-out predictions"
)

metric_columns = [

    "model",
    "MAE_log",
    "RMSE_log",
    "MAPE_percent",
    "Macro_MAPE_percent",
    "MAE_improvement_percent"
]

cv_metrics = select_columns(

    load(
        "final_cv_model_comparison.csv"
    ),

    metric_columns
)

test_metrics = select_columns(

    load(
        "test_model_comparison.csv"
    ),

    metric_columns
)

cv_metrics["evaluation"] = (
    "Cross-Validation"
)

test_metrics["evaluation"] = (
    "Held-Out Test"
)

cv_metrics["records"] = 369
cv_metrics["unique_cpus"] = 50

test_metrics["records"] = 102
test_metrics["unique_cpus"] = 13

fact_model_metrics = pd.concat(

    [cv_metrics, test_metrics],

    ignore_index=True
)

register(
    "FactModelMetrics",
    fact_model_metrics,
    ["model", "evaluation"],
    10,
    "Final CV and test model comparisons"
)
benchmark_metric_columns = [

    "model",
    "suite",
    "records",
    "unique_cpus",
    "MAE_log",
    "RMSE_log",
    "MAPE_percent"
]

cv_benchmark = select_columns(

    load("cv_benchmark_metrics.csv"),

    benchmark_metric_columns
)

test_benchmark = select_columns(

    load("test_benchmark_metrics.csv"),

    benchmark_metric_columns + ["R2_log"]
)

cv_benchmark["evaluation"] = (
    "Cross-Validation"
)

test_benchmark["evaluation"] = (
    "Held-Out Test"
)

cv_benchmark["R2_log"] = np.nan

fact_benchmark_metrics = pd.concat(

    [cv_benchmark, test_benchmark],

    ignore_index=True
)

register(
    "FactBenchmarkMetrics",
    fact_benchmark_metrics,
    ["model", "suite", "evaluation"],
    110,
    "CV and test benchmark metrics"
)
workload_metric_columns = [

    "model",
    "category",
    "records",
    "unique_cpus",
    "MAE_log",
    "RMSE_log",
    "MAPE_percent",
    "Macro_MAPE_percent",
    "Macro_MAE_log"
]

cv_workload = select_columns(

    load("cv_workload_metrics.csv"),

    workload_metric_columns
)

test_workload = select_columns(

    load("test_workload_metrics.csv"),

    workload_metric_columns
)

cv_workload["evaluation"] = (
    "Cross-Validation"
)

test_workload["evaluation"] = (
    "Held-Out Test"
)

fact_workload_metrics = pd.concat(

    [cv_workload, test_workload],

    ignore_index=True
)

register(
    "FactWorkloadMetrics",
    fact_workload_metrics,
    ["model", "category", "evaluation"],
    50,
    "CV and test workload metrics"
)
register(
    "FactCVFoldMetrics",
    load("cv_fold_metrics.csv"),
    ["model", "fold"],
    25,
    "Cross-validation fold metrics"
)
register(
    "FactCVStability",
    load("cv_model_stability.csv"),
    ["model"],
    5,
    "Cross-validation model stability"
)

print("VALIDATION FACT tables")
fact_benchmark_ranking = load(
    "test_ranking_metrics.csv"
).drop(
    columns=["category"]
)

register(
    "FactBenchmarkRanking",
    fact_benchmark_ranking,
    ["model", "suite"],
    55,
    "Held-out benchmark ranking metrics"
)
ranking_summary = load(
    "test_ranking_summary.csv"
)

ranking_summary[
    "top1_hit_rate_fraction"
] = ranking_summary["Top1_hit_rate"] / 100

ranking_summary[
    "top3_hit_rate_fraction"
] = ranking_summary["Top3_hit_rate"] / 100

register(
    "FactBenchmarkRankingSummary",
    ranking_summary,
    ["model"],
    5,
    "Benchmark recommendation summary"
)

register(
    "FactWorkloadValidation",
    load("validation_ranking_metrics.csv"),
    ["category"],
    6,
    "Workload recommendation validation"
)
register(
    "FactValidationCoverage",
    load("validation_workload_coverage.csv"),
    ["cpu_key", "category"],
    65,
    "Held-out workload observation coverage"
)

fact_validation_rankings = select_columns(

    load(
        "validation_workload_rankings.csv"
    ),

    [
        "cpu_key",
        "category",
        "actual_score",
        "predicted_score",
        "benchmark_count",
        "absolute_percentage_error",
        "actual_rank",
        "predicted_rank",
        "rank_difference",
        "absolute_rank_error"
    ]
)

fact_validation_rankings[
    "absolute_percentage_error_fraction"
] = (

    fact_validation_rankings[
        "absolute_percentage_error"
    ] / 100
)

register(
    "FactValidationRankings",
    fact_validation_rankings,
    ["cpu_key", "category"],
    42,
    "Complete-coverage workload rankings"
)

register(
    "FactValidationSummary",
    load(
        "validation_recommendation_summary.csv"
    ),
    [],
    1,
    "Aggregate workload recommendation quality"
)

print("EXPLAINABLE AI FACT tables")

feature_names = {

    "cores": "CPU Cores",

    "threads": "CPU Threads",

    "base_clock_ghz": "Base Clock",

    "boost_clock_ghz": "Boost Clock",

    "reported_tdp_w": "Reported TDP",

    "manufacturer": "Manufacturer",

    "suite": "Benchmark Suite"
}
impurity = load(
    "xai_impurity_importance.csv"
)

impurity["feature_name"] = (
    impurity["feature"]
    .map(feature_names)
    .fillna(impurity["feature"])
)

impurity["model"] = SELECTED_MODEL

register(
    "FactImpurityImportance",
    impurity,
    ["feature"],
    7,
    "Grouped impurity feature importance"
)
permutation = load(
    "xai_permutation_importance.csv"
)

permutation["feature_name"] = (
    permutation["feature_group"]
    .map(feature_names)
    .fillna(permutation["feature_group"])
)

permutation["model"] = SELECTED_MODEL

register(
    "FactPermutationImportance",
    permutation,
    ["feature_group"],
    8,
    "Grouped permutation importance"
)
error_thresholds = load(
    "error_analysis_thresholds.csv"
)

error_thresholds["model"] = SELECTED_MODEL

register(
    "FactErrorThresholds",
    error_thresholds,
    ["error_threshold_percent"],
    6,
    "Prediction error threshold analysis"
)
print("MANUFACTURER COMPARISON")

register(
    "FactManufacturerComparison",
    load("recommendation_amd_vs_intel.csv"),
    ["category"],
    6,
    "Predicted best AMD vs best Intel"
)

print("RELATIONSHIP VALIDATION")

cpu_facts = [

    "FactBenchmarkPerformance",

    "FactWorkloadScores",

    "FactOverallScores",

    "FactProfileRankings",

    "FactEvaluationPredictions",

    "FactValidationCoverage",

    "FactValidationRankings"
]

for fact in cpu_facts:

    add_relationship(
        "DimCPU",
        "cpu_key",
        fact
    )

benchmark_facts = [

    "FactBenchmarkPerformance",

    "FactEvaluationPredictions",

    "FactBenchmarkMetrics",

    "FactBenchmarkRanking"
]

for fact in benchmark_facts:

    add_relationship(
        "DimBenchmark",
        "suite",
        fact
    )

add_relationship(
    "DimWorkload",
    "category",
    "DimBenchmark"
)

workload_facts = [

    "FactWorkloadScores",

    "FactProfileWeights",

    "FactWorkloadMetrics",

    "FactValidationCoverage",

    "FactValidationRankings"
]

for fact in workload_facts:

    add_relationship(
        "DimWorkload",
        "category",
        fact
    )

model_facts = [

    "FactBenchmarkPerformance",

    "FactEvaluationPredictions",

    "FactModelMetrics",

    "FactBenchmarkMetrics",

    "FactWorkloadMetrics",

    "FactCVFoldMetrics",

    "FactCVStability",

    "FactBenchmarkRanking",

    "FactBenchmarkRankingSummary",

    "FactImpurityImportance",

    "FactPermutationImportance",

    "FactErrorThresholds"
]

for fact in model_facts:

    add_relationship(
        "DimModel",
        "model",
        fact
    )

for fact in [

    "FactProfileRankings",

    "FactProfileWeights"
]:

    add_relationship(
        "DimProfile",
        "profile",
        fact
    )

for fact in [

    "FactEvaluationPredictions",

    "FactModelMetrics",

    "FactBenchmarkMetrics",

    "FactWorkloadMetrics"
]:

    add_relationship(
        "DimEvaluation",
        "evaluation",
        fact
    )

for fact in [

    "FactWorkloadValidation",

    "FactManufacturerComparison"
]:

    add_relationship(
        "DimRecommendationScope",
        "category",
        fact
    )

relationships = pd.DataFrame(
    relationship_records
)

print(
    "Relationships validated:",
    len(relationships)
)

print(
    "Unmatched foreign keys:",
    relationships["unmatched_keys"].sum()
)

print("FINAL CONSISTENCY CHECKS")

expected_pairs = pd.MultiIndex.from_product(

    [
        dim_cpu["cpu_key"],
        dim_benchmark["suite"]
    ],

    names=["cpu_key", "suite"]
)

actual_pairs = pd.MultiIndex.from_frame(

    fact_benchmark[
        ["cpu_key", "suite"]
    ]
)

if set(expected_pairs) != set(actual_pairs):

    raise ValueError(
        "Incomplete CPU-benchmark prediction grid."
    )

print("Complete benchmark grid: PASSED")

expected_workload_pairs = (
    pd.MultiIndex.from_product(

        [
            dim_cpu["cpu_key"],
            CATEGORIES
        ]
    )
)

actual_workload_pairs = (
    pd.MultiIndex.from_frame(

        fact_workload[
            ["cpu_key", "category"]
        ]
    )
)

if set(expected_workload_pairs) != set(
    actual_workload_pairs
):

    raise ValueError(
        "Incomplete CPU-workload score grid."
    )

print("Complete workload grid: PASSED")

expected_profile_pairs = (
    pd.MultiIndex.from_product(

        [
            dim_cpu["cpu_key"],
            PROFILES
        ]
    )
)

actual_profile_pairs = (
    pd.MultiIndex.from_frame(

        fact_profile[
            ["cpu_key", "profile"]
        ]
    )
)

if set(expected_profile_pairs) != set(
    actual_profile_pairs
):

    raise ValueError(
        "Incomplete CPU-profile score grid."
    )

print("Complete profile grid: PASSED")

evaluation_counts = (
    fact_evaluation.groupby(
        ["evaluation", "model"]
    ).size()
)

for model in models:

    if evaluation_counts.get(
        ("Cross-Validation", model)
    ) != 369:

        raise ValueError(
            f"Invalid CV count: {model}"
        )

    if evaluation_counts.get(
        ("Held-Out Test", model)
    ) != 102:

        raise ValueError(
            f"Invalid test count: {model}"
        )

print("Model evaluation counts: PASSED")

calculated_mape = (

    fact_evaluation.groupby(
        ["evaluation", "model"]
    )["absolute_percentage_error"]

    .mean()

    .reset_index(

        name="calculated_MAPE_percent"
    )
)

mape_check = fact_model_metrics.merge(

    calculated_mape,

    on=["evaluation", "model"],

    validate="one_to_one"
)

if not np.allclose(

    mape_check["MAPE_percent"],

    mape_check["calculated_MAPE_percent"],

    atol=1e-4,

    rtol=1e-6
):

    raise ValueError(
        "Stored MAPE differs from prediction-level MAPE."
    )

print("Evaluation MAPE consistency: PASSED")

score_checks = [

    (fact_workload, "workload_score"),

    (fact_overall, "overall_score"),

    (fact_profile, "personalized_score")
]

for df, column in score_checks:

    if (
        df[column].isna().any()
        or not np.isfinite(df[column]).all()
        or (df[column] <= 0).any()
    ):

        raise ValueError(
            f"Invalid score values: {column}"
        )

print("Recommendation score validity: PASSED")

train = load(
    "cpu_train.csv",
    processed
)

test = load(
    "cpu_test.csv",
    processed
)

train_cpus = set(train["cpu_key"])
test_cpus = set(test["cpu_key"])

if train_cpus.intersection(test_cpus):

    raise ValueError(
        "Training and testing CPU overlap."
    )

if len(train_cpus) != 50:

    raise ValueError(
        "Unexpected training CPU count."
    )

if len(test_cpus) != 13:

    raise ValueError(
        "Unexpected testing CPU count."
    )

if set(oof["cpu_key"]) != train_cpus:

    raise ValueError(
        "OOF CPU set does not match training CPUs."
    )

if set(test_source["cpu_key"]) != test_cpus:

    raise ValueError(
        "Test prediction CPU set mismatch."
    )

print("CPU split integrity: PASSED")

print("EXPORTING POWER BI tables")

inventory_records = []
dictionary_records = []

for name, df in tables.items():

    filename = f"{name}.csv"
    df.to_csv(

        tables_dir / filename,

        index=False,

        encoding="utf-8-sig"
    )

    inventory_records.append({

        "table": name,

        "filename": filename,

        "table_type": (

            "Dimension"

            if name.startswith("Dim")

            else "Fact"
        ),

        "rows": len(df),

        "columns": len(df.columns),

        "key": " + ".join(
            table_keys[name]
        ),

        "missing_cells": int(
            df.isna().sum().sum()
        ),

        "duplicate_rows": int(
            df.duplicated().sum()
        ),

        "source": table_sources[name]
    })

    for column in df.columns:

        series = df[column]

        if pd.api.types.is_bool_dtype(series):

            powerbi_type = "True/False"

        elif pd.api.types.is_integer_dtype(series):

            powerbi_type = "Whole Number"

        elif pd.api.types.is_numeric_dtype(series):

            powerbi_type = "Decimal Number"

        else:

            powerbi_type = "Text"

        if column.endswith("_fraction"):

            display_format = "Percentage"

        elif column.endswith("_percent"):

            display_format = (
                "Decimal number; "
                "already in percentage points"
            )

        else:

            display_format = "Default"

        dictionary_records.append({

            "table": name,

            "column": column,

            "pandas_dtype": str(series.dtype),

            "suggested_powerbi_type": powerbi_type,

            "suggested_format": display_format,

            "is_key_column": (
                column in table_keys[name]
            ),

            "missing_count": int(
                series.isna().sum()
            ),

            "unique_non_null_values": int(
                series.nunique()
            )
        })

    print(
        f"Saved: {filename}"
    )
inventory = pd.DataFrame(
    inventory_records
)

data_dictionary = pd.DataFrame(
    dictionary_records
)

inventory.to_csv(

    audit / "powerbi_final_table_inventory.csv",

    index=False,

    encoding="utf-8-sig"
)

data_dictionary.to_csv(

    audit / "powerbi_final_data_dictionary.csv",

    index=False,

    encoding="utf-8-sig"
)

relationships.to_csv(

    audit / "powerbi_relationships.csv",

    index=False,

    encoding="utf-8-sig"
)

selected_test = fact_model_metrics[

    (
        fact_model_metrics["model"]
        == SELECTED_MODEL
    )

    &

    (
        fact_model_metrics["evaluation"]
        == "Held-Out Test"
    )

].iloc[0]

selected_cv = fact_model_metrics[

    (
        fact_model_metrics["model"]
        == SELECTED_MODEL
    )

    &

    (
        fact_model_metrics["evaluation"]
        == "Cross-Validation"
    )

].iloc[0]

print("CPUWISE PROJECT KPIs")

print("Total CPUs:", len(dim_cpu))

print(
    "AMD CPUs:",
    (dim_cpu["manufacturer"] == "AMD").sum()
)

print(
    "Intel CPUs:",
    (dim_cpu["manufacturer"] == "Intel").sum()
)

print("Benchmark suites:", len(dim_benchmark))

print("Workloads:", len(dim_workload))

print("Historical observations:", observed_count)

print(
    "Benchmark predictions:",
    len(fact_benchmark)
)

print(
    "Prediction-only combinations:",
    len(fact_benchmark) - observed_count
)

print("Training CPUs:", len(train_cpus))

print("Testing CPUs:", len(test_cpus))

print("Selected model:", SELECTED_MODEL)

print(
    "CV MAPE:",
    f"{selected_cv['MAPE_percent']:.2f}%"
)

print(
    "Test MAPE:",
    f"{selected_test['MAPE_percent']:.2f}%"
)

print(
    "Test MAE improvement:",
    f"{selected_test['MAE_improvement_percent']:.2f}%"
)

print("FINAL TABLE INVENTORY")

print(

    inventory[

        [
            "table",
            "table_type",
            "rows",
            "columns"
        ]

    ].to_string(index=False)
)

print("SUCCESS")

print(

    "Dimension tables:",

    (
        inventory["table_type"]
        == "Dimension"
    ).sum()
)

print(

    "Fact tables:",

    (
        inventory["table_type"]
        == "Fact"
    ).sum()
)

print("Total Power BI tables:", len(tables))

print("Total exported rows:", inventory["rows"].sum())

print("Relationships validated:", len(relationships))

print(

    "Unmatched foreign keys:",

    relationships["unmatched_keys"].sum()
)

print(

    "Duplicate rows:",

    inventory["duplicate_rows"].sum()
)

print("Documentation files generated: 3")

print("Original datasets modified: NO")

print("Model retrained: NO")

print("Model modified: NO")

print("Power BI tables saved:", tables_dir)

print("Power BI documentation saved:", audit)
