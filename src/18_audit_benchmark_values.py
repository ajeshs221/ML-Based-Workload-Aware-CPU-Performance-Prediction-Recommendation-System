from pathlib import Path
import pandas as pd
import re
root = Path(__file__).resolve().parents[1]
processed = root / "data" / "processed"
df = pd.read_csv(
    processed / "cpu_expanded_benchmarks.csv"
)

print("DATASET OVERVIEW")

print("Records:", len(df))
print("Unique CPUs:", df["cpu_key"].nunique())
print("Benchmark suites:", df["suite"].nunique())
print("Categories:", df["category"].nunique())

summary = (
    df.groupby(["category", "suite"])
    .agg(
        records=("performance", "size"),
        unique_cpus=("cpu_key", "nunique"),
        min_performance=("performance", "min"),
        median_performance=("performance", "median"),
        max_performance=("performance", "max"),
        min_samples=("sample_count", "min"),
        max_samples=("sample_count", "max")
    )
    .reset_index()
)

print("BENCHMARK STATISTICS")

print(
    summary.to_string(index=False)
)
print("MEASUREMENT VALIDATION")

print(
    "Missing performance:",
    df["performance"].isna().sum()
)

print(
    "Non-positive performance:",
    (df["performance"] <= 0).sum()
)

print(
    "Missing sample counts:",
    df["sample_count"].isna().sum()
)

print(
    "Sample counts below 3:",
    (df["sample_count"] < 3).sum()
)

print(
    "Duplicate CPU-suite pairs:",
    df.duplicated(["cpu_key", "suite"]).sum()
)

def has_uncertainty(value):
    return bool(
        re.search(r"\+/-|±", str(value))
    )

df["has_uncertainty"] = (
    df["perf"].apply(has_uncertainty)
)

uncertainty = (
    df.groupby("suite")
    .agg(
        records=("performance", "size"),
        uncertainty_records=("has_uncertainty", "sum")
    )
    .reset_index()
)

print("UNCERTAINTY COVERAGE")

print(
    uncertainty.to_string(index=False)
)
summary.to_csv(
    processed / "expanded_benchmark_statistics.csv",
    index=False
)

uncertainty.to_csv(
    processed / "expanded_uncertainty_coverage.csv",
    index=False
)

print("SUCCESS")
print("Benchmark measurement audit completed.")
print("Reports saved to data/processed/")
