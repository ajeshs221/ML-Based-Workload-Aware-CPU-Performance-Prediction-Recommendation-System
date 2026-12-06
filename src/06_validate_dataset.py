
from pathlib import Path
import pandas as pd
root = Path(__file__).resolve().parents[1]
data = root / "data" / "processed"
df = pd.read_csv(
    data / "cpu_matched_candidates.csv"
)
print("DATASET SHAPE")
print("Rows:", len(df))
print("Columns:", len(df.columns))
print("COLUMN NAMES")
print(df.columns.tolist())
print("MISSING VALUES")
print(df.isnull().sum().to_string())
print("DATA TYPES")
print(df.dtypes.to_string())
print("CPU SPECIFICATION SUMMARY")
print(
    df[["cores", "threads"]]
    .describe()
    .to_string()
)
print("BENCHMARK SUMMARY")
print(
    df.groupby("benchmark")["performance"]
    .agg(["count", "min", "median", "max"])
    .to_string()
)
print("MANUFACTURER DISTRIBUTION")
print(
    df.groupby("manufacturer")["cpu_model"]
    .nunique()
)
print("MISSING CORE/THREAD DATA")
missing_specs = df[
    df["cores"].isna() |
    df["threads"].isna()
]
print(missing_specs[
    ["cpu_model", "cores", "threads"]
].drop_duplicates().to_string(index=False))

print(" INVALID VALUES")
invalid = df[
    (df["performance"] <= 0) |
    (df["cores"] <= 0) |
    (df["threads"] <= 0)
]
print("Invalid rows:", len(invalid))
print("DUPLICATE CHECK")
duplicates = df.duplicated(
    subset=["cpu_model", "benchmark"]
)
print("Duplicate CPU-benchmark pairs:",
      duplicates.sum())
print("BENCHMARK COVERAGE")
coverage = pd.crosstab(
    df["cpu_model"],
    df["benchmark"]
)
print(coverage.to_string())
print("SAMPLE COUNT SUMMARY")
print(df["sample_count"].describe().to_string())
print("LOW SAMPLE COUNT RECORDS")
low_samples = df[
    df["sample_count"] < 3
]
print("Records with fewer than 3 samples:",
      len(low_samples))
print("SAVING VALIDATION SUMMARY")
summary = (
    df.groupby("benchmark")
    .agg(
        records=("cpu_model", "count"),
        unique_cpus=("cpu_model", "nunique"),
        min_performance=("performance", "min"),
        median_performance=("performance", "median"),
        max_performance=("performance", "max")
    )
    .reset_index()
)
summary.to_csv(
    data/ "benchmark_validation_summary.csv",
    index=False
)
print("Saved benchmark_validation_summary.csv")
print("Validation inspection completed.")
