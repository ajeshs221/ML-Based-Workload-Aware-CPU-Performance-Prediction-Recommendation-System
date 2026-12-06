
from pathlib import Path
import pandas as pd
import re
root = Path(__file__).resolve().parents[1]
source_a = root / "source_a"
processed = root / "data" / "processed"
processed.mkdir(parents=True, exist_ok=True)
df = pd.read_csv(
    processed / "cpu_matched_candidates.csv"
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

def parse_clock(value):
    if pd.isna(value):
        return None
    text = str(value).upper()
    match = re.search(
        r"(\d+(?:\.\d+)?)\s*(GHZ|MHZ)",
        text
    )
    if not match:
        return None
    number = float(match.group(1))
    unit = match.group(2)
    if unit == "MHZ":
        number = number / 1000

    return number

def parse_tdp(value):
    if pd.isna(value):
        return None
    text = str(value).upper()
    match = re.fullmatch(
        r"\s*(\d+(?:\.\d+)?)\s*W\s*",
        text
    )
    if match:
        return float(match.group(1))
    return None
amd["cpu_key"] = amd["Model"].apply(cpu_key)
amd_features = pd.DataFrame({

    "cpu_key": amd["cpu_key"],

    "spec_name": amd["Model"],

    "base_clock_ghz": amd[
        "Base Clock"
    ].apply(parse_clock),

    "boost_clock_ghz": amd[
        "Max. Boost Clock ¹ ²"
    ].apply(parse_clock),

    "reported_tdp_w": amd[
        "Default TDP"
    ].apply(parse_tdp),

    "cache_raw": amd["L3 Cache"],

    "cache_type": "AMD L3"
})
intel["cpu_key"] = intel["CpuName"].apply(cpu_key)

intel_features = pd.DataFrame({

    "cpu_key": intel["cpu_key"],

    "spec_name": intel["CpuName"],

    "base_clock_ghz": intel[
        "ClockSpeed"
    ].apply(parse_clock),

    "boost_clock_ghz": intel[
        "ClockSpeedMax"
    ].apply(parse_clock),

    "reported_tdp_w": intel[
        "MaxTDP"
    ].apply(parse_tdp),

    "cache_raw": intel["Cache"],

    "cache_type": "Intel reported cache"
})

features = pd.concat(
    [amd_features, intel_features],
    ignore_index=True
)
features = features.dropna(
    subset=["cpu_key", "spec_name"]
).copy()

valid_specs = df[
    ["cpu_key", "spec_name"]
].drop_duplicates()

features = features.merge(
    valid_specs,
    on=["cpu_key", "spec_name"],
    how="inner"
)

print("SPECIFICATION FILTER")
print(
    "Unique benchmark CPUs:",
    df["cpu_key"].nunique()
)
print(
    "Matching feature records:",
    len(features)
)
feature_columns = [
    "base_clock_ghz",
    "boost_clock_ghz",
    "reported_tdp_w",
    "cache_raw",
    "cache_type"
]
print("DUPLICATE CHECK")
duplicates = features[
    features.duplicated(
        subset=["cpu_key"],
        keep=False
    )
]
print("Duplicate feature records:", len(duplicates))
if not duplicates.empty:
    print("\nDuplicate CPU specifications:")
    print(
        duplicates[
            ["cpu_key", "spec_name"] + feature_columns
        ].sort_values("cpu_key").to_string(index=False)
    )
    conflicts = []
    for key, group in duplicates.groupby("cpu_key"):
        unique_values = group[
            feature_columns
        ].drop_duplicates()

        if len(unique_values) > 1:
            conflicts.append(key)
    if conflicts:

        raise ValueError(
            "Conflicting specifications found for: "
            + ", ".join(conflicts)
            + ". Manual inspection is required."
        )
    features = features.drop_duplicates(
        subset=["cpu_key"]
    )

    print(
        "Identical duplicate specifications removed."
    )
if features["cpu_key"].duplicated().any():

    raise ValueError(
        "Duplicate CPU keys remain after validation."
    )
enriched = df.merge(
    features.drop(columns=["spec_name"]),
    on="cpu_key",
    how="left",
    validate="many_to_one",
    indicator=True
)

print("FEATURE MATCH SUMMARY")
print(enriched["_merge"].value_counts())
if (enriched["_merge"] != "both").any():
    unmatched = enriched[
        enriched["_merge"] != "both"
    ]["cpu_model"].unique()

    raise ValueError(
        "Unmatched CPU specifications: "
        + ", ".join(unmatched)
    )

enriched = enriched.drop(columns=["_merge"])
print("ENRICHED DATASET")
print("Total benchmark records:", len(enriched))

print(
    "Unique CPU models:",
    enriched["cpu_key"].nunique()
)
if len(enriched) != len(df):

    raise ValueError(
        "Row count changed during feature enrichment."
    )
if enriched["cpu_key"].nunique() != df["cpu_key"].nunique():

    raise ValueError(
        "CPU count changed during feature enrichment."
    )
print("MISSING FEATURE VALUES")
print(
    enriched[feature_columns]
    .isna()
    .sum()
    .to_string()
)
print("CPU FEATURE EXAMPLES")
display_columns = [
    "cpu_model",
    "manufacturer",
    "cores",
    "threads",
    "base_clock_ghz",
    "boost_clock_ghz",
    "reported_tdp_w",
    "cache_raw"
]
print(
    enriched[display_columns]
    .drop_duplicates(subset=["cpu_model"])
    .sort_values("cpu_model")
    .to_string(index=False)
)
output_path = (
    processed / "cpu_enriched_candidates.csv"
)

enriched.to_csv(
    output_path,
    index=False
)

print("SUCCESS")
print("Enriched dataset saved successfully.")
print("File:", output_path)
print("Rows:", len(enriched))
print(
    "Unique CPUs:",
    enriched["cpu_key"].nunique()
)
