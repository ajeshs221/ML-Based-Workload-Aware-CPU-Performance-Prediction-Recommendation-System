
from pathlib import Path
import pandas as pd
import re
root = Path(__file__).resolve().parents[1]
processed = root / "data" / "processed"
merged = pd.read_csv(
    root / "source_b" / "merge.csv",
    low_memory=False
)
matched = pd.read_csv(
    processed / "cpu_matched_candidates.csv"
)
selected_suites = [
    "pts-build-llvm",
    "pts-build-gcc",
    "pts-build-linux-kernel",
    "pts-c-ray",
    "pts-povray",
    "pts-compress-7zip",
    "pts-compress-pbzip2",
    "pts-x264",
    "pts-x265",
    "pts-numpy",
    "pts-namd"
]
selected = merged[
    merged["suite"].isin(selected_suites)
].copy()
existing_descriptions = set(
    matched["descproc"].dropna().unique()
)
new = selected[
    ~selected["descproc"].isin(existing_descriptions)
].copy()

def is_desktop_candidate(name):

    if pd.isna(name):
        return False

    text = str(name).upper()
    if re.search(r"\b\d+\s*X\s+(AMD|INTEL)\b", text):
        return False
    excluded = [
        "EPYC",
        "XEON",
        "THREADRIPPER",
        "OPTERON"
    ]

    if any(word in text for word in excluded):
        return False

    if "AMD RYZEN" in text:

        match = re.search(
            r"\bRYZEN\s+[3579]\s+"
            r"(\d{4,5}[A-Z0-9]*)\b",
            text
        )

        if not match:
            return False

        model = match.group(1)
        if re.search(r"(HX|HS|HK|H|U)$", model):
            return False

        return True

    if "INTEL CORE" in text:
        match = re.search(
            r"\bI[3579]-(\d{4,5}[A-Z0-9]*)\b",
            text
        )

        if not match:
            return False

        model = match.group(1)

        if re.search(r"(HX|HK|HQ|H|U|G[1-7]|Y)$", model):
            return False

        return True

    return False


new["desktop_candidate"] = (
    new["descproc"].apply(is_desktop_candidate)
)

desktop = new[
    new["desktop_candidate"]
].copy()

coverage = (
    desktop.groupby("descproc")
    .agg(
        suite_count=("suite", "nunique"),
        records=("suite", "size")
    )
    .reset_index()
    .sort_values(
        ["suite_count", "records"],
        ascending=False
    )
)

print("EXPANSION OVERVIEW")

print(
    "Unique CPUs in selected suites:",
    selected["descproc"].nunique()
)

print(
    "New processor descriptions:",
    new["descproc"].nunique()
)

print(
    "New desktop CPU candidates:",
    len(coverage)
)

print("TOP 50 DESKTOP CANDIDATES")

print(
    coverage.head(50).to_string(index=False)
)

print("COVERAGE SUMMARY")

for minimum in [1, 3, 5, 7, 9, 11]:

    count = (
        coverage["suite_count"] >= minimum
    ).sum()

    print(
        f"New candidates with at least {minimum} suites: {count}"
    )

output = (
    processed / "cpu_expansion_candidates.csv"
)

coverage.to_csv(
    output,
    index=False
)

print("\nSaved:", output)
print("Inspection completed.")
