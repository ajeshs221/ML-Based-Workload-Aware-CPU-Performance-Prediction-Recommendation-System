
from pathlib import Path
import pandas as pd

root = Path(__file__).resolve().parents[1]
source_a = root / "source_a"
source_b = root / "source_b" / "data" / "suite"
print("AMD CPU PLATFORMS")
amd = pd.read_csv(source_a/ "amd-cpus.csv",low_memory=False)
print(amd["Platform"].value_counts(dropna=False))
amd_desktop = amd[
    amd["Platform"].astype(str).str.contains("desktop", case=False, na=False)]
print("\nAMD desktop CPU count:", len(amd_desktop))
print(
    amd_desktop[["Model", "Platform", "# of CPU Cores", "# of Threads"]].head(15).to_string(index=False))
print("INTEL CPU MARKET SEGMENTS")
intel = pd.read_csv(source_a / "intel-cpus.csv",low_memory=False)
print(intel["MarketSegment"].value_counts(dropna=False))
intel_desktop = intel[intel["MarketSegment"].astype(str).str.contains("desktop", case=False, na=False)]
print("\nIntel desktop CPU count:", len(intel_desktop))
print(
    intel_desktop[["CpuName", "MarketSegment", "CoreCount", "ThreadCount"]].head(15).to_string(index=False))


print("SOURCE B CPU TYPES")
selected_files = [
    "pts-build-linux-kernel.csv",
    "pts-build-llvm.csv",
    "pts-build-gcc.csv",
    "pts-build-ffmpeg.csv"
]

for filename in selected_files:
    path = source_b / filename
    if not path.exists():
        print("\nFile not found:", filename)
        continue
    df = pd.read_csv(path)
    descriptions = df["descproc"].fillna("")
    categories = {"AMD Ryzen": descriptions.str.contains(r"AMD Ryzen", case=False, regex=True),
        "AMD Threadripper": descriptions.str.contains(
            r"Threadripper", case=False, regex=True
        ),
        "AMD EPYC": descriptions.str.contains(
            r"EPYC", case=False, regex=True
        ),
        "Intel Core": descriptions.str.contains(
            r"Intel Core", case=False, regex=True
        ),
        "Intel Xeon": descriptions.str.contains(
            r"Xeon", case=False, regex=True
        ),
        "Other": ~descriptions.str.contains(
            r"AMD Ryzen|Threadripper|EPYC|Intel Core|Xeon",
            case=False,
            regex=True
        )
    }

    print("\nBenchmark:", filename)
    for category, mask in categories.items():
        print(f"{category}: {mask.sum()}")
    print("\nRyzen and Intel Core examples:")
    desktop_candidates = df[
        descriptions.str.contains(
            r"AMD Ryzen|Intel Core",
            case=False,
            regex=True
        )
    ]
    print(
        desktop_candidates[
            ["descproc", "nbproc", "perf"]
        ].head(15).to_string(index=False)
    )
print("\nDesktop CPU inspection completed.")
