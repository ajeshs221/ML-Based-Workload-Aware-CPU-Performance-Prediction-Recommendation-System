from pathlib import Path
import pandas as pd
root = Path(__file__).resolve().parents[1]
processed = root / "data" / "processed"
df = pd.read_csv(
    processed / "cpu_expanded_benchmarks.csv"
)
metadata = (
    df[["suite", "category"]]
    .drop_duplicates()
    .sort_values(["category", "suite"])
    .reset_index(drop=True)
)

metadata["unit"] = "UNVERIFIED"
metadata["direction"] = "UNVERIFIED"
metadata["configuration"] = "UNVERIFIED"
metadata["verification_status"] = "PENDING"
stats = (
    df.groupby("suite")
    .agg(
        cpu_count=("cpu_key", "nunique"),
        min_value=("performance", "min"),
        median_value=("performance", "median"),
        max_value=("performance", "max")
    )
    .reset_index()
)

metadata = metadata.merge(
    stats,
    on="suite",
    how="left",
    validate="one_to_one"
)

print("BENCHMARK METADATA")

print(metadata.to_string(index=False))

print("VERIFICATION STATUS")

print(
    metadata["verification_status"]
    .value_counts()
    .to_string()
)

output = processed / "benchmark_metadata.csv"

metadata.to_csv(output, index=False)

print("SUCCESS")
print("Saved:", output)
print("Benchmark metadata template created.")
