from pathlib import Path
import pandas as pd
root = Path(__file__).resolve().parents[1]
source_b = root / "source_b"
suite = source_b / "data" / "suite"
BENCHMARKS = [
    "pts-build-linux-kernel.csv",
    "pts-build-llvm.csv",
    "pts-build-gcc.csv",
    "pts-build-ffmpeg.csv"
]
print("BENCHMARK FILES")
for filename in BENCHMARKS:
    path = suite / filename
    if not path.exists():
        print("Missing:", filename)
        continue
    df = pd.read_csv(path)
    print("\nBenchmark:", filename)
    print("Rows:", len(df))
    print("Columns:", df.columns.tolist())
    print("\nFirst 3 original records:")
    print(
        df.head(3).to_string(index=False)
    )
print("POSSIBLE METADATA FILES")
keywords = [
    "readme",
    "metadata",
    "description",
    "benchmark",
    "suite",
    "test"
]
matches = []
for path in source_b.rglob("*"):
    if not path.is_file():
        continue
    name = path.name.lower()
    if any(word in name for word in keywords):
        matches.append(path)
print("Matching files found:", len(matches))
for path in matches[:50]:
    print(path.relative_to(root))
print("TOP-LEVEL SOURCE B FILES")
for path in source_b.iterdir():
    print(
        "[DIR]" if path.is_dir() else "[FILE]",
        path.name
    )
print("Metadata inspection completed.")
