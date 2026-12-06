from pathlib import Path
import pandas as pd
root = Path(__file__).resolve().parents[1]
processed = root / "data" / "processed"
metadata_path = processed / "benchmark_metadata.csv"
benchmark_path = processed / "cpu_expanded_benchmarks.csv"

metadata = pd.read_csv(metadata_path)
benchmarks = pd.read_csv(benchmark_path)

definitions = {
    "pts-compress-7zip": ("MIPS", "HIGHER"),
    "pts-compress-pbzip2": ("Seconds", "LOWER"),
    "pts-build-gcc": ("Seconds", "LOWER"),
    "pts-build-linux-kernel": ("Seconds", "LOWER"),
    "pts-build-llvm": ("Seconds", "LOWER"),
    "pts-x264": ("FPS", "HIGHER"),
    "pts-x265": ("FPS", "HIGHER"),
    "pts-c-ray": ("Seconds", "LOWER"),
    "pts-povray": ("Seconds", "LOWER"),
    "pts-namd": ("days/ns", "LOWER"),
    "pts-numpy": ("Score", "HIGHER")
}
actual_suites = set(benchmarks["suite"].unique())
defined_suites = set(definitions)

if actual_suites != defined_suites:
    raise ValueError(
        "Benchmark definitions do not match dataset.\n"
        f"Missing: {actual_suites - defined_suites}\n"
        f"Extra: {defined_suites - actual_suites}"
    )

if metadata["suite"].duplicated().any():
    raise ValueError("Duplicate metadata suite names.")

final = metadata.copy()

final["unit"] = final["suite"].map(
    lambda s: definitions[s][0]
)

final["direction"] = final["suite"].map(
    lambda s: definitions[s][1]
)

final["configuration"] = (
    "Historical configuration not independently verified"
)

final["verification_status"] = (
    "METRIC_DIRECTION_SUPPORTED"
)

final["verification_method"] = (
    "User-provided benchmark profile definitions "
    "and percentile correlation audit"
)
assert final["direction"].isin(
    ["HIGHER", "LOWER"]
).all()

check = benchmarks.merge(
    final[["suite", "unit", "direction"]],
    on="suite",
    how="left",
    validate="many_to_one"
)

if check["direction"].isna().any():
    raise ValueError("Some benchmarks lack metadata.")

print("FINAL BENCHMARK METADATA")

print(
    final[
        [
            "suite",
            "category",
            "unit",
            "direction",
            "verification_status"
        ]
    ].to_string(index=False)
)

print("DIRECTION SUMMARY")

print(
    final["direction"].value_counts().to_string()
)

print("DATASET VALIDATION")

print("Benchmark records:", len(check))
print("Unique CPUs:", check["cpu_key"].nunique())
print("Benchmark suites:", check["suite"].nunique())
print("Missing directions:", check["direction"].isna().sum())

output = processed / "benchmark_metadata_final.csv"

final.to_csv(output, index=False)

print("SUCCESS")
print("Saved:", output)
print("Benchmark metadata finalized.")
