from pathlib import Path
import numpy as np
import pandas as pd
root = Path(__file__).resolve().parents[1]
processed = root / "data" / "processed"
benchmark_path = processed / "cpu_expanded_benchmarks.csv"
metadata_path = processed / "benchmark_metadata_final.csv"
output_path = processed / "cpu_ml_targets.csv"
df = pd.read_csv(benchmark_path)
metadata = pd.read_csv(metadata_path)
print("ORIGINAL DATA")
print("Rows:", len(df))
print("CPUs:", df["cpu_key"].nunique())
print("Suites:", df["suite"].nunique())
required_metadata = ["suite", "unit", "direction"]
missing = set(required_metadata) - set(metadata.columns)
if missing:
    raise ValueError(f"Missing metadata columns: {missing}")
if metadata["suite"].duplicated().any():
    raise ValueError("Duplicate benchmark metadata.")
df = df.merge(
    metadata[required_metadata],
    on="suite",
    how="left",
    validate="many_to_one"
)
if df["direction"].isna().any():
    raise ValueError("Missing benchmark directions.")
if not df["direction"].isin(["HIGHER", "LOWER"]).all():
    raise ValueError("Invalid benchmark direction.")
df["performance"] = pd.to_numeric(
    df["performance"],
    errors="coerce"
)
if df["performance"].isna().any():
    raise ValueError("Missing or invalid performance values.")
if (df["performance"] <= 0).any():
    raise ValueError("Performance must be positive.")
df["log_performance"] = np.log(df["performance"])
df["ml_target"] = np.where(
    df["direction"] == "HIGHER",
    df["log_performance"],
    -df["log_performance"]
)
if not np.isfinite(df["ml_target"]).all():
    raise ValueError("Non-finite ML targets detected.")

if df.duplicated(subset=["cpu_key", "suite"]).any():
    raise ValueError("Duplicate CPU-benchmark pairs.")
print("ML TARGET SUMMARY")
summary = (
    df.groupby(["category", "suite", "direction"])
      .agg(
          records=("ml_target", "size"),
          min_target=("ml_target", "min"),
          max_target=("ml_target", "max")
      )
      .reset_index()
)
print(summary.to_string(index=False))
print("VALIDATION")
print("Rows:", len(df))
print("CPUs:", df["cpu_key"].nunique())
print("Suites:", df["suite"].nunique())
print("Missing targets:", df["ml_target"].isna().sum())
print("Infinite targets:", np.isinf(df["ml_target"]).sum())
df.to_csv(output_path, index=False)
print("SUCCESS")
print("Saved:", output_path)
