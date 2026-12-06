
from pathlib import Path
import pandas as pd
import re

root= Path(__file__).resolve().parents[1]
source_a = root / "source_a"
processed = root / "data" / "processed"

benchmarks = pd.read_csv(
    processed / "benchmark_candidates.csv"
)
amd = pd.read_csv(
    source_a / "amd-cpus.csv",
    low_memory=False
)
intel = pd.read_csv(
    source_a / "intel-cpus.csv",
    low_memory=False
)
def cpu_key(name):
    if pd.isna(name):
        return None
    text = str(name).upper()
    text = text.replace("™", " ")
    text = text.replace("®", " ")
    text = re.sub(r"\s+", " ", text).strip()
    if "RYZEN" in text and "THREADRIPPER" not in text:

        match = re.search(
            r"\bRYZEN\s+(?:[3579]\s+)?"
            r"(\d{4,5}[A-Z0-9]*)\b",
            text
        )

        if match:
            return "AMD_" + match.group(1)
    if "INTEL" in text and "CORE" in text:

        match = re.search(
            r"\bI[3579]-(\d{4,5}[A-Z0-9]*)\b",
            text
        )
        if match:
            return "INTEL_" + match.group(1)
        match = re.search(
            r"\bCORE\s+(\d{4,5}[A-Z0-9]*)\b",
            text
        )
        if match:
            return "INTEL_" + match.group(1)
    return None
amd = amd[
    amd["Platform"].astype(str).str.contains(
        "Desktop|Boxed Processor",
        case=False,
        regex=True,
        na=False
    )
].copy()
amd["cpu_key"] = amd["Model"].apply(cpu_key)
amd_specs = pd.DataFrame({
    "cpu_key": amd["cpu_key"],
    "spec_name": amd["Model"],
    "manufacturer": "AMD",
    "cores": amd["# of CPU Cores"],
    "threads": amd["# of Threads"],
    "platform": amd["Platform"]
})
intel = intel[
    intel["MarketSegment"].astype(str).str.contains(
        "Desktop",
        case=False,
        na=False
    )
].copy()
intel["cpu_key"] = intel["CpuName"].apply(cpu_key)
intel_specs = pd.DataFrame({
    "cpu_key": intel["cpu_key"],
    "spec_name": intel["CpuName"],
    "manufacturer": "Intel",
    "cores": intel["CoreCount"],
    "threads": intel["ThreadCount"],
    "platform": intel["MarketSegment"]
})
specs = pd.concat(
    [amd_specs, intel_specs],
    ignore_index=True
)
specs = specs.dropna(subset=["cpu_key"])
benchmarks["cpu_key"] = benchmarks[
    "cpu_model"
].apply(cpu_key)
key_counts = specs["cpu_key"].value_counts()
ambiguous_keys = set(
    key_counts[key_counts > 1].index
)
print("AMBIGUOUS SPECIFICATION KEYS")
print("Number:", len(ambiguous_keys))
if ambiguous_keys:
    print(
        specs[
            specs["cpu_key"].isin(ambiguous_keys)
        ][["cpu_key", "spec_name", "platform"]]
        .sort_values("cpu_key")
        .to_string(index=False)
    )
unique_specs = specs[
    ~specs["cpu_key"].isin(ambiguous_keys)
].copy()
merged = benchmarks.merge(
    unique_specs,
    on="cpu_key",
    how="left",
    validate="many_to_one",
    indicator=True
)
merged["match_status"] = merged["_merge"].map({
    "both": "matched",
    "left_only": "unmatched"
}).astype(str)
merged.loc[
    merged["cpu_key"].isin(ambiguous_keys),
    "match_status"
] = "ambiguous"
merged = merged.drop(columns=["_merge"])
print(" MATCH SUMMARY")
print("Benchmark records:", len(benchmarks))
print("Unique benchmark CPUs:",
      benchmarks["cpu_model"].nunique())
print("Record match status:")
print(merged["match_status"].value_counts())
print("Unique CPUs by match status:")
print(
    merged.groupby("match_status")["cpu_model"]
    .nunique()
)
print("UNMATCHED CPUS")
unmatched = merged[
    merged["match_status"] != "matched"
][["cpu_model", "cpu_key", "match_status"]]
print(
    unmatched.drop_duplicates()
    .sort_values("cpu_model")
    .to_string(index=False)
)

print("MATCHED EXAMPLES")
print(
    merged[
        merged["match_status"] == "matched"
    ][
        [
            "cpu_model",
            "spec_name",
            "cores",
            "threads",
            "benchmark",
            "performance"
        ]
    ].head(20).to_string(index=False)
)

merged.to_csv(
    processed / "cpu_benchmark_join_audit.csv",
    index=False
)
matched = merged[
    merged["match_status"] == "matched"
].copy()
matched.to_csv(
    processed / "cpu_matched_candidates.csv",
    index=False
)
print("Files saved successfully:")
print("cpu_benchmark_join_audit.csv")
print("cpu_matched_candidates.csv")
