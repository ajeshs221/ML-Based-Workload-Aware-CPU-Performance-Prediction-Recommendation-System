from pathlib import Path
import pandas as pd
root = Path(__file__).resolve().parents[1]

processed = root / "data" / "processed"
results = root / "results"

powerbi = root / "powerbi"
audit = powerbi / "audit"
tables = powerbi / "tables"

audit.mkdir(parents=True, exist_ok=True)
tables.mkdir(parents=True, exist_ok=True)
source_files = []

for folder in [processed, results]:

    if not folder.exists():
        raise FileNotFoundError(
            f"Missing source folder: {folder}"
        )

    source_files.extend(
        sorted(folder.glob("*.csv"))
    )

if not source_files:
    raise ValueError("No CSV files found.")

print("POWER BI SOURCE DISCOVERY")

print("Project root:", root)
print("CSV files discovered:", len(source_files))
inventory_records = []
column_records = []
key_records = []
failed_files = []

candidate_keys = [

    ["cpu_key"],

    ["suite"],

    ["category"],

    ["model"],

    ["profile"],

    ["cpu_key", "suite"],

    ["cpu_key", "category"],

    ["cpu_key", "profile"],

    ["profile", "category"],

    ["model", "suite"],

    ["model", "category"],

    ["model", "fold"],

    ["model", "cpu_key", "suite"],

    ["config_id", "fold"]
]

for path in source_files:

    relative_path = str(
        path.relative_to(root)
    )

    try:

        df = pd.read_csv(path)

    except Exception as error:

        failed_files.append({
            "file": relative_path,
            "error": str(error)
        })

        print(
            f"\nFAILED: {relative_path}"
        )

        print(error)

        continue

    row_count = len(df)
    column_count = len(df.columns)

    duplicate_rows = int(
        df.duplicated().sum()
    )

    missing_cells = int(
        df.isna().sum().sum()
    )

    total_cells = row_count * column_count

    missing_percent = (
        missing_cells / total_cells * 100
        if total_cells > 0
        else 0
    )
    inventory_records.append({

        "file": relative_path,

        "filename": path.name,

        "source_folder": str(
            path.parent.relative_to(root)
        ),

        "rows": row_count,

        "columns": column_count,

        "duplicate_rows": duplicate_rows,

        "missing_cells": missing_cells,

        "missing_percent": missing_percent,

        "file_size_kb": (
            path.stat().st_size / 1024
        ),

        "column_names": ", ".join(
            df.columns.astype(str)
        )
    })
    for column in df.columns:

        series = df[column]

        non_null = series.dropna()

        examples = (
            non_null.astype(str)
            .drop_duplicates()
            .head(3)
            .tolist()
        )

        column_records.append({

            "file": relative_path,

            "column": column,

            "pandas_dtype": str(
                series.dtype
            ),

            "non_null_count": int(
                series.notna().sum()
            ),

            "missing_count": int(
                series.isna().sum()
            ),

            "unique_non_null_values": int(
                series.nunique(dropna=True)
            ),

            "example_values": " | ".join(
                examples
            )
        })
    unique_keys = []

    for keys in candidate_keys:

        if not set(keys).issubset(df.columns):
            continue

        missing_key_rows = int(
            df[keys].isna().any(axis=1).sum()
        )

        duplicate_key_rows = int(
            df.duplicated(
                subset=keys,
                keep=False
            ).sum()
        )

        valid_unique_key = (
            row_count > 0
            and missing_key_rows == 0
            and duplicate_key_rows == 0
        )

        key_name = " + ".join(keys)

        key_records.append({

            "file": relative_path,

            "candidate_key": key_name,

            "rows": row_count,

            "missing_key_rows": missing_key_rows,

            "duplicate_key_rows": duplicate_key_rows,

            "is_unique_non_null": valid_unique_key
        })

        if valid_unique_key:

            unique_keys.append(key_name)

    print(f"\nFILE: {relative_path}")

    print(
        f"Rows: {row_count} | "
        f"Columns: {column_count} | "
        f"Duplicate rows: {duplicate_rows}"
    )

    print(
        "Columns:",
        ", ".join(df.columns)
    )

    print(
        "Potential unique keys:",
        "; ".join(unique_keys)
        if unique_keys
        else "None detected"
    )
inventory = pd.DataFrame(
    inventory_records
)

data_dictionary = pd.DataFrame(
    column_records
)

key_audit = pd.DataFrame(
    key_records,
    columns=[
        "file",
        "candidate_key",
        "rows",
        "missing_key_rows",
        "duplicate_key_rows",
        "is_unique_non_null"
    ]
)

failed = pd.DataFrame(
    failed_files,
    columns=["file", "error"]
)

if inventory.empty:
    raise ValueError(
        "No source datasets could be read."
    )

inventory.to_csv(
    audit / "powerbi_source_inventory.csv",
    index=False
)

data_dictionary.to_csv(
    audit / "powerbi_data_dictionary.csv",
    index=False
)

key_audit.to_csv(
    audit / "powerbi_key_audit.csv",
    index=False
)

failed.to_csv(
    audit / "powerbi_failed_sources.csv",
    index=False
)

important_prefixes = (

    "recommendation_",

    "personalized_",

    "validation_",

    "model_comparison",

    "final_model",

    "test_",

    "cv_",

    "shap_",

    "permutation_",

    "gradient_boosting_",

    "benchmark_metadata_final"
)

important = inventory[
    inventory["filename"].str.startswith(
        important_prefixes
    )
].copy()

print(" POTENTIAL POWER BI SOURCES")

print(
    important[
        [
            "filename",
            "rows",
            "columns",
            "duplicate_rows"
        ]
    ].to_string(index=False)
)
print("DATA QUALITY SUMMARY")

print(
    "Datasets successfully read:",
    len(inventory)
)

print(
    "Datasets containing duplicate rows:",
    int(
        (
            inventory["duplicate_rows"] > 0
        ).sum()
    )
)

print(
    "Datasets containing missing values:",
    int(
        (
            inventory["missing_cells"] > 0
        ).sum()
    )
)

print(
    "Empty datasets:",
    int(
        (
            inventory["rows"] == 0
        ).sum()
    )
)

print(
    "Failed datasets:",
    len(failed)
)

print(
    "Data dictionary records:",
    len(data_dictionary)
)

print(
    "Potential key checks:",
    len(key_audit)
)
if failed.empty:

    print("SUCCESS")

else:

    print("audit COMPLETED WITH WARNINGS")

print("Source CSV files:", len(source_files))
print("Audit CSV files generated: 4")
print("Original datasets modified: NO")
print("Model retrained: NO")
print("Model modified: NO")

print("Audit files saved:", audit)
print("Power BI tables folder:", tables)
