
from pathlib import Path
import pandas as pd
root = Path(__file__).resolve().parents[1]
processed = root / "data" / "processed"
merged = pd.read_csv(
    root / "source_b" / "merge.csv",
    low_memory=False
)
matched = pd.read_csv(
    processed / "cpu_matched_candidates.csv"
)
workloads = {
    "Development": [
        "pts-build-llvm",
        "pts-build-gcc",
        "pts-build-linux-kernel"
    ],
    "Rendering": [
        "pts-c-ray",
        "pts-povray"
    ],
    "Compression": [
        "pts-compress-7zip",
        "pts-compress-pbzip2"
    ],
    "Media": [
        "pts-x264",
        "pts-x265"
    ],
    "Scientific": [
        "pts-numpy",
        "pts-namd"
    ]
}

suite_to_category = {
    suite: category
    for category, suites in workloads.items()
    for suite in suites
}
cpu_mapping = (
    matched[["descproc", "cpu_key", "cpu_model"]]
    .drop_duplicates()
)
if cpu_mapping["descproc"].duplicated().any():
    raise ValueError(
        "One benchmark description maps to multiple CPUs."
    )
selected = merged[
    merged["suite"].isin(suite_to_category)
].copy()
selected = selected.merge(
    cpu_mapping,
    on="descproc",
    how="inner",
    validate="many_to_one"
)
selected["category"] = selected["suite"].map(
    suite_to_category
)
duplicates = selected.duplicated(
    subset=["cpu_key", "suite"]
)
if duplicates.any():
    raise ValueError(
        "Duplicate CPU-suite observations found."
    )

print("SELECTED DATASET")
print("Records:", len(selected))
print("Unique CPUs:", selected["cpu_key"].nunique())
print("Benchmark suites:", selected["suite"].nunique())
suite_coverage = (
    selected.groupby(["cpu_key", "cpu_model"])["suite"]
    .nunique()
    .reset_index(name="suite_count")
)
category_coverage = (
    selected.groupby(["cpu_key", "cpu_model"])["category"]
    .nunique()
    .reset_index(name="category_count")
)
coverage = suite_coverage.merge(
    category_coverage,
    on=["cpu_key", "cpu_model"],
    validate="one_to_one"
)
all_cpus = matched[
    ["cpu_key", "cpu_model"]
].drop_duplicates()

coverage = all_cpus.merge(
    coverage,
    on=["cpu_key", "cpu_model"],
    how="left",
    validate="one_to_one"
)

coverage[["suite_count", "category_count"]] = (
    coverage[["suite_count", "category_count"]]
    .fillna(0)
    .astype(int)
)

print("CPU COVERAGE")
print(
    coverage.sort_values(
        ["category_count", "suite_count"],
        ascending=False
    ).to_string(index=False)
)

print("COVERAGE SUMMARY")
for minimum in range(1, 6):
    count = (
        coverage["category_count"] >= minimum
    ).sum()

    print(
        f"CPUs with at least {minimum} categories: {count}"
    )

print("CATEGORY COUNTS")
print(
    selected.groupby("category")["cpu_key"]
    .nunique()
    .to_string()
)
print("SAVE RESULTS")
coverage.to_csv(
    processed / "cpu_workload_coverage.csv",
    index=False
)
selected.to_csv(
    processed / "selected_workload_candidates.csv",
    index=False
)
print("Saved CPU coverage and selected workload data.")