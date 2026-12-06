
from pathlib import Path
import pandas as pd

root = Path(__file__).resolve().parents[1]
source_a = root / "source_a"
amd = pd.read_csv(
    source_a / "amd-cpus.csv",
    low_memory=False
)
intel = pd.read_csv(
    source_a / "intel-cpus.csv",
    low_memory=False
)
keywords = [
    "clock",
    "frequency",
    "cache",
    "tdp",
    "power",
    "memory",
    "core",
    "thread",
    "architecture",
    "generation"
]
def inspect_features(df, manufacturer):
    print(f"{manufacturer} FEATURE COLUMNS")
    selected = [
        col for col in df.columns
        if any(
            keyword in col.lower()
            for keyword in keywords
        )
    ]
    for col in selected:
        non_null = df[col].notna().sum()
        print(
            f"{col} | "
            f"Non-null: {non_null}/{len(df)}"
        )
    print(f"{manufacturer} SAMPLE VALUES")

    for col in selected:
        examples = (
            df[col]
            .dropna()
            .astype(str)
            .unique()[:5]
        )
        print(f"{col}:")
        print(list(examples))
inspect_features(amd, "AMD")
inspect_features(intel, "INTEL")
print("Feature inspection completed.")
