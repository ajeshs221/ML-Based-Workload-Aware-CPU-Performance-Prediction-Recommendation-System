from pathlib import Path
import pandas as pd
import re
root = Path(__file__).resolve().parents[1]
processed = root / "data" / "processed"
source_a = root / "source_a"
source_b = root / "source_b"
old = pd.read_csv(
    processed / "cpu_enriched_candidates.csv"
)

audit = pd.read_csv(
    processed / "cpu_expansion_match_audit.csv"
)

merged = pd.read_csv(
    source_b / "merge.csv",
    low_memory=False
)

amd = pd.read_csv(
    source_a / "amd-cpus.csv",
    low_memory=False
)

intel = pd.read_csv(
    source_a / "intel-cpus.csv",
    low_memory=False
)
def parse_clock(value):
    if pd.isna(value):
        return None

    match = re.search(
        r"(\d+(?:\.\d+)?)\s*(GHZ|MHZ)",
        str(value).upper()
    )

    if not match:
        return None

    number = float(match.group(1))

    if match.group(2) == "MHZ":
        number /= 1000

    return number

def parse_tdp(value):
    if pd.isna(value):
        return None

    match = re.fullmatch(
        r"\s*(\d+(?:\.\d+)?)\s*W\s*",
        str(value).upper()
    )

    return float(match.group(1)) if match else None

def parse_performance(value):
    if pd.isna(value):
        return None

    match = re.match(
        r"^\s*(\d+(?:\.\d+)?)",
        str(value)
    )

    return float(match.group(1)) if match else None

new_cpus = audit[
    audit["match_status"] == "MATCHED"
].copy()

if new_cpus["cpu_key"].duplicated().any():
    raise ValueError("Duplicate new CPU keys.")

if new_cpus["descproc"].duplicated().any():
    raise ValueError("Duplicate new CPU descriptions.")

if set(new_cpus["cpu_key"]) & set(old["cpu_key"]):
    raise ValueError(
        "New CPUs overlap with existing CPUs."
    )
amd_specs = amd.set_index("Model")
intel_specs = intel.set_index("CpuName")

records = []

for _, cpu in new_cpus.iterrows():

    name = cpu["spec_name"]
    manufacturer = cpu["manufacturer"]

    if manufacturer == "AMD":

        spec = amd_specs.loc[name]

        if isinstance(spec, pd.DataFrame):
            raise ValueError(
                f"Duplicate AMD specification: {name}"
            )

        base = parse_clock(spec["Base Clock"])
        boost = parse_clock(spec["Max. Boost Clock ¹ ²"])
        tdp = parse_tdp(spec["Default TDP"])
        cache = spec["L3 Cache"]
        cache_type = "AMD L3"

    else:

        spec = intel_specs.loc[name]

        if isinstance(spec, pd.DataFrame):
            raise ValueError(
                f"Duplicate Intel specification: {name}"
            )

        base = parse_clock(spec["ClockSpeed"])
        boost = parse_clock(spec["ClockSpeedMax"])
        tdp = parse_tdp(spec["MaxTDP"])
        cache = spec["Cache"]
        cache_type = "Intel reported cache"

    records.append({
        "cpu_key": cpu["cpu_key"],
        "cpu_model": cpu["descproc"],
        "descproc": cpu["descproc"],
        "spec_name": name,
        "manufacturer": manufacturer,
        "cores": cpu["cores"],
        "threads": cpu["threads"],
        "platform": cpu["platform"],
        "base_clock_ghz": base,
        "boost_clock_ghz": boost,
        "reported_tdp_w": tdp,
        "cache_raw": cache,
        "cache_type": cache_type
    })

new_specs = pd.DataFrame(records)
spec_columns = [
    "cpu_key",
    "cpu_model",
    "descproc",
    "spec_name",
    "manufacturer",
    "cores",
    "threads",
    "platform",
    "base_clock_ghz",
    "boost_clock_ghz",
    "reported_tdp_w",
    "cache_raw",
    "cache_type"
]

old_specs = old[
    spec_columns
].drop_duplicates(subset=["cpu_key"])

all_specs = pd.concat(
    [old_specs, new_specs],
    ignore_index=True
)

if all_specs["cpu_key"].duplicated().any():
    raise ValueError("Duplicate CPU keys in combined specs.")

print("COMBINED CPU SPECS")
print("Unique CPUs:", len(all_specs))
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

benchmarks = merged[
    merged["suite"].isin(suite_to_category)
].copy()

benchmarks["category"] = (
    benchmarks["suite"].map(suite_to_category)
)

benchmarks["performance"] = (
    benchmarks["perf"].apply(parse_performance)
)

benchmarks["sample_count"] = pd.to_numeric(
    benchmarks["nbproc"],
    errors="coerce"
)
description_map = all_specs[
    ["descproc", "cpu_key"]
].drop_duplicates()

if description_map["descproc"].duplicated().any():
    raise ValueError(
        "CPU descriptions map to multiple keys."
    )

selected = benchmarks.merge(
    description_map,
    on="descproc",
    how="inner",
    validate="many_to_one"
)

expanded = selected.merge(
    all_specs.drop(columns=["descproc"]),
    on="cpu_key",
    how="left",
    validate="many_to_one"
)

if expanded.duplicated(
    subset=["cpu_key", "suite"]
).any():
    raise ValueError(
        "Duplicate CPU-benchmark records found."
    )

if expanded["performance"].isna().any():
    raise ValueError(
        "Missing or invalid benchmark measurements."
    )

if (expanded["performance"] <= 0).any():
    raise ValueError(
        "Non-positive benchmark measurements found."
    )

if expanded["sample_count"].isna().any():
    raise ValueError(
        "Missing benchmark sample counts."
    )

if expanded["cpu_key"].nunique() != len(all_specs):
    raise ValueError(
        "Some CPUs have no selected benchmark results."
    )
print("EXPANDED DATASET")

print("Records:", len(expanded))
print("Unique CPUs:", expanded["cpu_key"].nunique())
print("Benchmark suites:", expanded["suite"].nunique())
print("Workload categories:", expanded["category"].nunique())

print("CATEGORY COVERAGE")

print(
    expanded.groupby("category")
    .agg(
        records=("performance", "count"),
        unique_cpus=("cpu_key", "nunique")
    )
    .to_string()
)

print("MISSING FEATURES")

feature_columns = [
    "cores",
    "threads",
    "base_clock_ghz",
    "boost_clock_ghz",
    "reported_tdp_w",
    "cache_raw"
]

print(
    expanded[feature_columns]
    .isna()
    .sum()
    .to_string()
)
output = (
    processed / "cpu_expanded_benchmarks.csv"
)

expanded.to_csv(
    output,
    index=False
)

print("SUCCESS")
print("Saved:", output)
print("Expanded CPU dataset created successfully.")
