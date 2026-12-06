from pathlib import Path
import pandas as pd

root=Path(__file__).resolve().parents[1]
source_a=root/"source_a"
source_b=root/"source_b" / "data" /"suite"
print("source A CPU specs")
for file_path in source_a.glob("*.csv"):
    print("File: ",file_path.name)
    try:
        df=pd.read_csv(file_path,low_memory=False)
        print("Total records:", len(df))
        print("Total columns:", len(df.columns))
        print("\nColumn names:")
        print(df.columns.tolist())
        print("\nFirst 5 records:")
        print(df.head().to_string(index=False))
    except Exception as e:
        print("Error reading file:", e)
print("source B  BENCHMARK RESULTS")  
selected_files = [
    "pts-build-linux-kernel.csv",
    "pts-build-llvm.csv",
    "pts-build-gcc.csv",
    "pts-build-ffmpeg.csv"
]
for filename in selected_files:
    file_path = source_b/ filename
    print("BENCHMARK:", filename)
    if not file_path.exists():
        print("File not found:", filename)
        continue
    try:
        df = pd.read_csv(file_path)
        print("Total records:", len(df))
        print("Unique CPU descriptions:", df["descproc"].nunique())
        print("\nFirst 10 records:")
        print(
            df[["descproc", "percentile", "nbproc", "perf"]]
            .head(10)
            .to_string(index=False)
        )
    except Exception as e:
        print("Error reading file:", e)
print("\nInspection of both sources completed.")