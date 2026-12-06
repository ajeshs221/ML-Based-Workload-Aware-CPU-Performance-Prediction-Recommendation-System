from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder
)
root = Path(__file__).resolve().parents[1]
processed = root / "data" / "processed"
models = root / "models"
results = root / "results"

models.mkdir(parents=True, exist_ok=True)
results.mkdir(parents=True, exist_ok=True)

train = pd.read_csv(processed / "cpu_train.csv")
test = pd.read_csv(processed / "cpu_test.csv")
numeric_features = [
    "cores",
    "threads",
    "base_clock_ghz",
    "boost_clock_ghz",
    "reported_tdp_w"
]

categorical_features = [
    "manufacturer",
    "suite"
]

features = numeric_features + categorical_features

target = "ml_target"

required = features + [target, "cpu_key"]

print("SELECTED FEATURES")

print("Numerical features:", numeric_features)
print("Categorical features:", categorical_features)
print("Total input features:", len(features))
print("Target:", target)

for name, data in [
    ("Training", train),
    ("Testing", test)
]:

    missing = set(required) - set(data.columns)

    if missing:
        raise ValueError(
            f"{name}: Missing columns {missing}"
        )

    if data["cpu_key"].isna().any():
        raise ValueError(
            f"{name}: Missing CPU identifiers."
        )

    if not np.isfinite(data[target]).all():
        raise ValueError(
            f"{name}: Invalid target values."
        )

overlap = (
    set(train["cpu_key"])
    & set(test["cpu_key"])
)

if overlap:
    raise ValueError("CPU leakage detected.")
X_train = train[features].copy()
X_test = test[features].copy()

y_train = train[target].copy()
y_test = test[target].copy()

for column in numeric_features:

    X_train[column] = pd.to_numeric(
        X_train[column],
        errors="coerce"
    )

    X_test[column] = pd.to_numeric(
        X_test[column],
        errors="coerce"
    )

    X_train[column] = X_train[column].replace(
        [np.inf, -np.inf], np.nan
    )

    X_test[column] = X_test[column].replace(
        [np.inf, -np.inf], np.nan
    )

    for name, data in [
        ("Training", X_train),
        ("Testing", X_test)
    ]:
        if (data[column].dropna() <= 0).any():
            raise ValueError(
                f"{name}: Non-positive {column}"
            )

    if X_train[column].isna().all():
        raise ValueError(
            f"Entire training feature is missing: {column}"
        )
missing_summary = pd.DataFrame({
    "train_missing": X_train.isna().sum(),
    "test_missing": X_test.isna().sum()
})

print("MISSING FEATURE VALUES")

print(missing_summary.to_string())

print("TRAINING NUMERIC STATISTICS")

print(
    X_train[numeric_features]
    .describe()
    .round(3)
    .to_string()
)

print("CATEGORICAL VALUES")

for column in categorical_features:

    print(f"\n{column}:")

    print(
        X_train[column]
        .value_counts(dropna=False)
        .to_string()
    )

numeric_transformer = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "scaler",
            StandardScaler()
        )
    ]
)

categorical_transformer = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            )
        )
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        (
            "numeric",
            numeric_transformer,
            numeric_features
        ),
        (
            "categorical",
            categorical_transformer,
            categorical_features
        )
    ],
    remainder="drop"
)

X_train_processed = preprocessor.fit_transform(
    X_train
)

X_test_processed = preprocessor.transform(
    X_test
)

feature_names = (
    preprocessor.get_feature_names_out()
)

if not np.isfinite(X_train_processed).all():
    raise ValueError(
        "Invalid processed training features."
    )

if not np.isfinite(X_test_processed).all():
    raise ValueError(
        "Invalid processed testing features."
    )

assert (
    X_train_processed.shape[1]
    == X_test_processed.shape[1]
)

assert len(X_train_processed) == len(y_train)
assert len(X_test_processed) == len(y_test)

print("PREPROCESSING SUMMARY")

print("Original training shape:", X_train.shape)
print("Original testing shape:", X_test.shape)

print(
    "Processed training shape:",
    X_train_processed.shape
)

print(
    "Processed testing shape:",
    X_test_processed.shape
)

print(
    "Total processed features:",
    len(feature_names)
)

print("processed FEATURE NAMES")

for i, name in enumerate(feature_names, start=1):
    print(f"{i:2d}. {name}")

fitted_imputer = (
    preprocessor
    .named_transformers_["numeric"]
    .named_steps["imputer"]
)

imputation_summary = pd.DataFrame({
    "feature": numeric_features,
    "training_median": fitted_imputer.statistics_
})

print("NUMERIC IMPUTATION VALUES")

print(
    imputation_summary
    .round(4)
    .to_string(index=False)
)
train_features = X_train.copy()
test_features = X_test.copy()

train_features["cpu_key"] = train["cpu_key"]
test_features["cpu_key"] = test["cpu_key"]

train_features[target] = y_train
test_features[target] = y_test

train_features.to_csv(
    processed / "ml_train_features.csv",
    index=False
)

test_features.to_csv(
    processed / "ml_test_features.csv",
    index=False
)

train_processed_df = pd.DataFrame(
    X_train_processed,
    columns=feature_names
)

test_processed_df = pd.DataFrame(
    X_test_processed,
    columns=feature_names
)

train_processed_df["cpu_key"] = (
    train["cpu_key"].to_numpy()
)

test_processed_df["cpu_key"] = (
    test["cpu_key"].to_numpy()
)

train_processed_df[target] = y_train.to_numpy()
test_processed_df[target] = y_test.to_numpy()

train_processed_df.to_csv(
    processed / "ml_train_processed.csv",
    index=False
)

test_processed_df.to_csv(
    processed / "ml_test_processed.csv",
    index=False
)
joblib.dump(
    preprocessor,
    models / "feature_preprocessor.joblib"
)

missing_summary.to_csv(
    results / "feature_missing_summary.csv"
)

imputation_summary.to_csv(
    results / "feature_imputation_summary.csv",
    index=False
)

pd.DataFrame({
    "feature": feature_names
}).to_csv(
    results / "processed_feature_names.csv",
    index=False
)

print("FINAL VALIDATION")

print(
    "Missing processed training values:",
    np.isnan(X_train_processed).sum()
)

print(
    "Missing processed testing values:",
    np.isnan(X_test_processed).sum()
)

print("CPU overlap:", len(overlap))

print("SUCCESS")

print("Feature preprocessing completed.")
print("Datasets saved:", processed)
print("Preprocessor saved:", models)
print("Feature reports saved:", results)
