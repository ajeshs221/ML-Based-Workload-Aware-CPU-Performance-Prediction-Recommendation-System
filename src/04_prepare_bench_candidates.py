
from pathlib import Path
import pandas as pd
import re

root = Path(__file__).resolve().parents[1]

source_b = root / "source_b" / "data" / "suite"
output = root / "data" / "processed"
output.mkdir(parents=True, exist_ok=True)

BENCHMARKS = {
    "pts-build-linux-kernel.csv": "Linux Kernel Build",
    "pts-build-llvm.csv": "LLVM Compilation",
    "pts-build-gcc.csv": "GCC Compilation",
    "pts-build-ffmpeg.csv": "FFmpeg Build"
}


def extract_cpu_model(description):
    text = str(description)

    if re.search(r"\b\d+\s*x\s+", text, re.I):
        return None
    if re.search(r"Threadripper", text, re.I):
        return None
    amd = re.search(
        r"\bRyzen\s+[3579]\s+"
        r"(\d{4,5}[A-Z0-9]*)\b",
        text,
        re.I
    )
    if amd:
        model = amd.group(1).upper()
        if re.search(r"(HX|HS|HK|U|H)$", model):
            return None
        return "AMD Ryzen " + model
    intel = re.search(
        r"\bCore\s+i[3579]-(\d{4,5}[A-Z0-9]*)\b",
        text,
        re.I
    )
    if intel:
        model = intel.group(1).upper()
        if re.search(r"(HX|HK|HQ|U|H|G[1-7])$", model):
            return None
        return "Intel Core " + model
    return None


def parse_performance(value):
    if pd.isna(value):
        return None
    match = re.match(
        r"^\s*([0-9]+(?:\.[0-9]+)?)",
        str(value)
    )
    if match:
        return float(match.group(1))
    return None


all_data = []
for filename, benchmark_name in BENCHMARKS.items():

    file_path = source_b / filename
    if not file_path.exists():
        print("Missing file:", filename)
        continue
    df = pd.read_csv(file_path)
    df["cpu_model"] = df["descproc"].apply(
        extract_cpu_model
    )
    df["performance"] = df["perf"].apply(
        parse_performance
    )
    df["sample_count"] = pd.to_numeric(
        df["nbproc"],
        errors="coerce"
    )
    df = df.dropna(
        subset=["cpu_model", "performance"]
    ).copy()
    df["benchmark"] = benchmark_name
    df["source_file"] = filename
    df = df[
        [
            "cpu_model",
            "descproc",
            "benchmark",
            "performance",
            "sample_count",
            "perf",
            "source_file"
        ]
    ]

    all_data.append(df)
    print(
        f"{benchmark_name}: "
        f"{len(df)} candidate records, "
        f"{df['cpu_model'].nunique()} unique CPUs"
    )
if not all_data:
    raise RuntimeError(
        "No benchmark records were loaded. "
        "Check the Source B folder."
    )
combined = pd.concat(
    all_data,
    ignore_index=True
)

combined.to_csv(
    output / "benchmark_candidates.csv",
    index=False
)

print("DATASET SUMMARY")
print("Total candidate benchmark records:", len(combined))
print(
    "Unique CPU models:",
    combined["cpu_model"].nunique()
)
print("Records per benchmark:")
print(combined["benchmark"].value_counts())
print("Unique CPU models per benchmark:")
print(
    combined.groupby("benchmark")["cpu_model"]
    .nunique()
)
print("BENCHMARK COVERAGE")
coverage = (
    combined.groupby("cpu_model")["benchmark"]
    .nunique()
    .reset_index(name="benchmark_count")
    .sort_values(
        ["benchmark_count", "cpu_model"],
        ascending=[False, True]
    )
)
print(coverage.to_string(index=False))
print("CPUs with at least 2 benchmarks:",
      (coverage["benchmark_count"] >= 2).sum())

print("CPUs with all 4 benchmarks:",
      (coverage["benchmark_count"] == 4).sum())

print("DUPLICATE CHECK")
duplicates = combined[
    combined.duplicated(
        subset=["cpu_model", "benchmark"],
        keep=False
    )
]
print(
    "Records sharing the same CPU and benchmark:",
    len(duplicates)
)
if not duplicates.empty:
    print(
        duplicates[
            [
                "cpu_model",
                "benchmark",
                "descproc",
                "performance"
            ]
        ].to_string(index=False)
    )
print("SAVED")
print(output / "benchmark_candidates.csv")
