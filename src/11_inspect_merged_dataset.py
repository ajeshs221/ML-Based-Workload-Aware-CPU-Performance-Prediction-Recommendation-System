from pathlib import Path
import pandas as pd
root = Path(__file__).resolve().parents[1]
merged_file = root / "source_b" / "merge.csv"
print("MERGED DATASET INSPECTION")
if not merged_file.exists():
    raise FileNotFoundError(
        f"File not found: {merged_file}"
    )
df = pd.read_csv(
    merged_file,
    low_memory=False
)
print("DATASET SHAPE")
print("Rows:", len(df))
print("Columns:", len(df.columns))

print("COLUMN NAMES")
for col in df.columns:
    print(col)
print("FIRST 5 RECORDS")
print(
    df.head(5).to_string(index=False)
)

print("MISSING VALUES")
print(
    df.isna()
    .sum()
    .sort_values(ascending=False)
    .head(20)
    .to_string()
)
print("DATA TYPES")
print(df.dtypes.to_string())
print("POSSIBLE BENCHMARK COLUMNS")
keywords = [
    "benchmark",
    "test",
    "suite",
    "perf",
    "score",
    "unit",
    "time",
    "cpu",
    "processor"
]
matching_columns = [
    col for col in df.columns
    if any(
        word in col.lower()
        for word in keywords
    )
]
print(matching_columns)
print("Inspection completed.")
