from pathlib import Path
import pandas as pd
root = Path(__file__).resolve().parents[1]
source_b = root / "source_b"
processed = root / "data" / "processed"
processed.mkdir(parents=True, exist_ok=True)
df = pd.read_csv(
    source_b / "merge.csv",
    low_memory=False
)
matched = pd.read_csv(
    processed / "cpu_matched_candidates.csv"
)
print("DATASET OVERVIEW")
print("Total records:", len(df))
print("Unique benchmark suites:", df["suite"].nunique())
print("Unique processor identifiers:", df["idproc"].nunique())
print("Unique processor descriptions:", df["descproc"].nunique())
coverage = df.groupby("suite").agg(
    records=("idproc", "size"),
    unique_processors=("idproc", "nunique")
).reset_index()
coverage = coverage.sort_values(
    ["unique_processors", "records"],
    ascending=False
)
print("TOP 40 BENCHMARK SUITES")
print(
    coverage.head(40).to_string(index=False)
)

known_descriptions = set(
    matched["descproc"].dropna().unique()
)

existing_cpu_records = df[
    df["descproc"].isin(known_descriptions)
].copy()

existing_coverage = (
    existing_cpu_records.groupby("suite")
    .agg(
        records=("idproc", "size"),
        matched_processors=("descproc", "nunique")
    )
    .reset_index()
    .sort_values(
        ["matched_processors", "records"],
        ascending=False
    )
)

print(" COVERAGE FOR EXISTING CPU DESCRIPTIONS ")
print(
    existing_coverage.head(40).to_string(index=False)
)

print(
    "\nTotal matching records:",
    len(existing_cpu_records)
)

print(
    "Matching benchmark suites:",
    existing_cpu_records["suite"].nunique()
)
coverage.to_csv(
    processed / "all_benchmark_coverage.csv",
    index=False
)

existing_coverage.to_csv(
    processed / "existing_cpu_benchmark_coverage.csv",
    index=False
)
print("SUCCESS")
print("Benchmark coverage analysis completed.")
print("Results saved to data/processed/")