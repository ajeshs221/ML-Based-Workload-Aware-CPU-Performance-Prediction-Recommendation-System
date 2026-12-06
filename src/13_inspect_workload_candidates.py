
from pathlib import Path
import pandas as pd
import re
root = Path(__file__).resolve().parents[1]
source_b = root / "source_b"
processed = root / "data" / "processed"
merged = pd.read_csv(source_b / "merge.csv",low_memory=False)
matched = pd.read_csv(processed / "cpu_matched_candidates.csv")
candidates = {
    "Software Development": [
        "pts-build-llvm",
        "pts-build-gcc",
        "pts-build-linux-kernel",
        "pts-build-ffmpeg"
    ],
    "Rendering": [
        "pts-c-ray",
        "pts-povray",
        "pts-smallpt"
    ],
    "Compression": [
        "pts-compress-7zip",
        "pts-compress-pbzip2",
        "pts-compress-gzip"
    ],
    "Media Processing": [
        "pts-x264",
        "pts-x265",
        "pts-ffmpeg"
    ],
    "Scientific Computing": [
        "pts-numpy",
        "pts-namd",
        "pts-scimark2"
    ]
}
known_descriptions = set(
    matched["descproc"].dropna().unique()
)

results = []
print("WORKLOAD COVERAGE")
for category, suites in candidates.items():
    for suite in suites:
        subset = merged[
            merged["suite"] == suite
        ].copy()
        existing = subset[
            subset["descproc"].isin(known_descriptions)
        ]
        results.append({
            "category": category,
            "suite": suite,
            "all_processors": subset["idproc"].nunique(),
            "existing_cpus": existing["descproc"].nunique(),
            "matching_records": len(existing)
        })
coverage = pd.DataFrame(results)
print(coverage.to_string(index=False))
print("PERFORMANCE EXAMPLES")
for category, suites in candidates.items():
    print(f"\n--- {category} ---")
    for suite in suites:
        subset = merged[
            (merged["suite"] == suite)
            & (merged["descproc"].isin(known_descriptions))
        ]
        print(f"\n{suite}: {len(subset)} matching records")
        if not subset.empty:
            print(
                subset[
                    ["descproc", "perf", "percentile", "nbproc"]
                ]
                .head(3)
                .to_string(index=False)
            )
print("SAVE RESULTS")
output = (
    processed / "workload_candidate_coverage.csv"
)
coverage.to_csv(output, index=False)
print("Saved:", output)
print("Inspection completed.")
