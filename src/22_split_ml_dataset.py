from pathlib import Path
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
root = Path(__file__).resolve().parents[1]
processed = root / "data" / "processed"
input_path = processed / "cpu_ml_targets.csv"
train_path = processed / "cpu_train.csv"
test_path = processed / "cpu_test.csv"

df = pd.read_csv(input_path)

required = ["cpu_key", "suite", "ml_target"]
missing = set(required) - set(df.columns)

if missing:
    raise ValueError(f"Missing columns: {missing}")

if df[required].isna().any().any():
    raise ValueError("Missing CPU keys, suites or targets.")

print("ORIGINAL DATA")
print("Rows:", len(df))
print("Unique CPUs:", df["cpu_key"].nunique())
print("Benchmark suites:", df["suite"].nunique())
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(
        df,
        groups=df["cpu_key"]
    )
)

train = df.iloc[train_idx].copy()
test = df.iloc[test_idx].copy()
train_cpus = set(train["cpu_key"])
test_cpus = set(test["cpu_key"])

overlap = train_cpus.intersection(test_cpus)

if overlap:
    raise ValueError(
        f"CPU leakage detected: {overlap}"
    )

all_suites = set(df["suite"])

missing_train = all_suites - set(train["suite"])
missing_test = all_suites - set(test["suite"])

if missing_train or missing_test:
    raise ValueError(
        "Some benchmark suites are absent from a split.\n"
        f"Missing in train: {missing_train}\n"
        f"Missing in test: {missing_test}"
    )

if len(train) + len(test) != len(df):
    raise ValueError("Split row count mismatch.")

print("TRAIN / TEST SUMMARY")

print("Training rows:", len(train))
print("Testing rows:", len(test))

print("Training CPUs:", len(train_cpus))
print("Testing CPUs:", len(test_cpus))

print("CPU overlap:", len(overlap))
train_counts = train["suite"].value_counts()
test_counts = test["suite"].value_counts()

coverage = pd.DataFrame({
    "train_records": train_counts,
    "test_records": test_counts
}).fillna(0).astype(int)

coverage.index.name = "suite"

print("BENCHMARK COVERAGE")
print(coverage.to_string())

train.to_csv(train_path, index=False)
test.to_csv(test_path, index=False)

print("SUCCESS")
print("Training file:", train_path)
print("Testing file:", test_path)
