from pathlib import Path
import pandas as pd
import re
root = Path(__file__).resolve().parents[1]
processed = root / "data" / "processed"
source_a = root / "source_a"
candidates = pd.read_csv(
    processed / "cpu_expansion_candidates.csv"
)
amd = pd.read_csv(
    source_a / "amd-cpus.csv",
    low_memory=False
)
intel = pd.read_csv(
    source_a / "intel-cpus.csv",
    low_memory=False
)
candidates = candidates[
    candidates["suite_count"] >= 5
].copy()

def extract_cpu_key(name):

    if pd.isna(name):
        return None

    text = str(name).upper()
    text = text.replace("™", " ").replace("®", " ")
    text = re.sub(r"\s+", " ", text).strip()

    if "AMD" in text and "RYZEN" in text:

        if "THREADRIPPER" in text:
            return None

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

amd_specs = pd.DataFrame({
    "cpu_key": amd["Model"].apply(extract_cpu_key),
    "spec_name": amd["Model"],
    "manufacturer": "AMD",
    "platform": amd["Platform"],
    "cores": pd.to_numeric(
        amd["# of CPU Cores"], errors="coerce"
    ),
    "threads": pd.to_numeric(
        amd["# of Threads"], errors="coerce"
    )
})

intel_specs = pd.DataFrame({
    "cpu_key": intel["CpuName"].apply(extract_cpu_key),
    "spec_name": intel["CpuName"],
    "manufacturer": "Intel",
    "platform": intel["MarketSegment"],
    "cores": pd.to_numeric(
        intel["CoreCount"], errors="coerce"
    ),
    "threads": pd.to_numeric(
        intel["ThreadCount"], errors="coerce"
    )
})

specs = pd.concat(
    [amd_specs, intel_specs],
    ignore_index=True
)

desktop_platforms = {
    "DESKTOP",
    "BOXED PROCESSOR"
}

specs = specs[
    specs["platform"]
    .astype(str)
    .str.upper()
    .str.strip()
    .isin(desktop_platforms)
].copy()

specs = specs.dropna(
    subset=["cpu_key", "cores", "threads"]
)

candidates["cpu_key"] = (
    candidates["descproc"].apply(extract_cpu_key)
)

matches = candidates.merge(
    specs,
    on="cpu_key",
    how="left",
    indicator=True
)

match_counts = (
    matches.groupby("descproc")["spec_name"]
    .count()
    .rename("spec_match_count")
)

matches = matches.merge(
    match_counts,
    on="descproc",
    how="left"
)

def classify(row):

    if pd.isna(row["cpu_key"]):
        return "NO_CPU_KEY"

    if row["spec_match_count"] == 0:
        return "NO_DESKTOP_SPEC_MATCH"

    if row["spec_match_count"] > 1:
        return "AMBIGUOUS_SPEC_MATCH"

    return "MATCHED"


matches["match_status"] = matches.apply(
    classify,
    axis=1
)

print("EXPANSION MATCH SUMMARY")

summary = (
    matches.groupby("match_status")["descproc"]
    .nunique()
)

print(summary.to_string())

print("CANDIDATE MATCH DETAILS")
display_cols = [
    "descproc",
    "suite_count",
    "cpu_key",
    "spec_name",
    "platform",
    "cores",
    "threads",
    "match_status"
]

print(
    matches[display_cols]
    .sort_values(
        ["match_status", "suite_count"],
        ascending=[True, False]
    )
    .to_string(index=False)
)
output = (
    processed / "cpu_expansion_match_audit.csv"
)

matches.to_csv(
    output,
    index=False
)
print("\nSaved:", output)
print("Expansion validation completed.")
