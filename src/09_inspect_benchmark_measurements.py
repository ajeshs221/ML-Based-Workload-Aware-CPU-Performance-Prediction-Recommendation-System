from pathlib import Path
import pandas as pd
import re
root = Path(__file__).resolve().parents[1]
data = root / "data" / "processed"
df = pd.read_csv(
    data / "cpu_enriched_candidates.csv"
)

def parse_uncertainty(value):
    if pd.isna(value):
        return None
    match = re.search(
        r"\+/-\s*(\d+(?:\.\d+)?)",
        str(value)
    )
    if match:
        return float(match.group(1))
    return None
df["reported_uncertainty"] = df["perf"].apply(
    parse_uncertainty
)

df["has_uncertainty"] = (
    df["reported_uncertainty"].notna()
)
print("BENCHMARK MEASUREMENTS")
summary = df.groupby("benchmark").agg(
    records=("performance", "count"),
    unique_cpus=("cpu_key", "nunique"),
    minimum=("performance", "min"),
    median=("performance", "median"),
    maximum=("performance", "max"),
    min_samples=("sample_count", "min"),
    median_samples=("sample_count", "median"),
    max_samples=("sample_count", "max"),
    uncertainty_records=("has_uncertainty", "sum")
)
print(summary.to_string())

print("UNCERTAINTY EXAMPLES")
examples = df[
    df["has_uncertainty"]
][
    [
        "cpu_model",
        "benchmark",
        "perf",
        "performance",
        "reported_uncertainty",
        "sample_count"
    ]
]
print(examples.head(20).to_string(index=False))
print("BENCHMARK SOURCE FILES")
print(
    df[["benchmark", "source_file"]]
    .drop_duplicates()
    .to_string(index=False)
)
print("PERFORMANCE BY MANUFACTURER")
print(
    df.groupby(
        ["benchmark", "manufacturer"]
    )["performance"]
    .agg(["count", "median", "min", "max"])
    .to_string()
)
print("SAVING INSPECTION OUTPUT")
output = data / "benchmark_measurement_inspection.csv"
df.to_csv(output, index=False)
print("Saved:", output)
print("Inspection completed.")
