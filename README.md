# ML-Based-Workload-Aware CPU Performance Prediction & Recommendation System

This is a machine learning-based desktop CPU performance prediction and recommendation system that integrates AMD and Intel processor specifications with historical benchmark data. It predicts benchmark performance and generates personalized CPU recommendations based on workload priorities and hardware constraints.


![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Machine%20Learning-F7931E?logo=scikitlearn&logoColor=white)
![Power BI](https://img.shields.io/badge/Power%20BI-Analytics-F2C811?logo=powerbi&logoColor=black)

## Project Overview

Choosing a CPU based only on core count, clock speed or manufacturer does not necessarily identify the best processor for a particular workload. Benchmark results also have incomplete coverage across processor models.

This system addresses these challenges by learning relationships between CPU specifications and historical benchmark performance, predicting missing benchmark combinations and translating predictions into workload-specific recommendations.

### Key Features

- Integration and standardization of AMD and Intel CPU specifications and historical benchmark data.
- Comparison of four regression models against a benchmark-specific median baseline.
- CPU-grouped cross-validation and held-out processor testing.
- Prediction of benchmark performance for combinations with and without historical observations.
- Personalized recommendations using adjustable workload weights and hardware constraints.
- Model explainability through feature importance and ranking evaluation.
- Three interactive Power BI dashboard pages.

## Dataset

| Metric | Value |
|---|---:|
| Desktop CPU models | 63 |
| AMD / Intel processors | 28 / 35 |
| Benchmark suites | 11 |
| Workload categories | 5 |
| Historical CPU–benchmark observations | 471 |
| Predicted CPU–benchmark combinations | 693 |
| Combinations without historical observations | 222 |
| Historical benchmark coverage | 67.97% |
| Training / held-out CPUs | 50 / 13 |


### Workload Categorization

| Workload | Benchmark suites | Historical observations |
|---|---|---:|
| Software Development | GCC, Linux Kernel Build, LLVM | 71 |
| Rendering | C-Ray, POV-Ray | 92 |
| Compression | 7-Zip, Parallel BZIP2 | 93 |
| Media Processing | x264, x265 | 106 |
| Scientific Computing | NAMD, NumPy | 109 |
| **Total** | **11 suites** | **471** |

## System Architecture & Methodology

```mermaid
flowchart TD
    A[AMD and Intel CPU Specifications] --> C[Data Cleaning and CPU Identity Matching]
    B[Historical Benchmark Data] --> C
    C --> D[Feature Engineering and Target Transformation]
    D --> E[CPU-Grouped Train/Test Split]
    E --> F[5-Fold Grouped Cross-Validation]
    F --> G[Gradient Boosting Model Selection]
    E --> H[Held-Out Test Data]
    G --> I[Independent Model Evaluation]
    H --> I
    G --> J[Full Catalog Benchmark Predictions]
    J --> K[Benchmark Normalization and Workload Scoring]
    K --> L[Personalized CPU Ranking]
    I --> M[Power BI Dashboards]
    L --> M
```

The prediction model uses CPU cores, threads, base clock, boost clock, reported TDP, manufacturer and benchmark identity. Benchmark performance is transformed into direction-aware logarithmic targets to account for differences between higher-is-better and lower-is-better metrics.

The dataset was split by CPU identity into 50 training processors (369 observations) and 13 held-out processors (102 observations), preventing the same processor from appearing in both partitions. Five-fold grouped cross-validation was used to evaluate 54 feature-based model configurations. Preprocessing and suite-specific reference targets were fitted within the training folds. The final model was selected by cross-validation log MAE before held-out evaluation.

## Machine Learning Results

| Model | Cross-Validation MAPE | Held-Out Test MAPE |
|---|---:|---:|
| Median Baseline | 45.01% | 59.98% |
| Linear Regression | 17.30% | 26.02% |
| Ridge Regression | 17.18% | 25.89% |
| Random Forest | 16.74% | 18.61% |
| **Gradient Boosting** | **14.47%** | **14.89%** |

Gradient Boosting achieved the lowest cross-validation log MAE and the lowest held-out MAPE among the evaluated approaches.

| Key evaluation metric | Result |
|---|---:|
| Held-out MAPE | **14.89%** |
| Held-out log MAE | 0.1463 |
| Log MAE reduction vs. median baseline | **73.64%** |
| Mean benchmark Spearman correlation (9 eligible suites) | 0.9394 |
| Mean workload Spearman correlation (4 eligible workloads) | 0.9215 |
| Workload Top-1 hit rate | 50% (2/4) |
| Workload Top-3 hit rate | 100% (4/4) |

The actual best processor was included among the top three predicted recommendations in all four eligible workload rankings. Top-3 hit rate measures shortlist effectiveness, not numerical prediction accuracy.

### Model Explainability

CPU threads (55.54%) and cores (15.69%) were the two most important features according to Gradient Boosting's impurity-based feature importance. Benchmark identity accounted for 12.68%. These values describe model reliance rather than causal contributions to actual CPU performance.

## Personalized CPU Recommendation Engine

Predicted benchmark results are normalized against training-derived, benchmark-specific reference values, where a relative score of 100 represents reference performance and higher scores indicate better predicted performance. Benchmark scores are aggregated using geometric means within each workload; user-defined workload weights are then applied using a weighted geometric mean.

Users can specify workload priorities, manufacturer, maximum reported TDP, minimum core/thread counts, clock speed and historical coverage requirements, as well as the number of recommendations to return.

Example: balanced workload weights (20 each), both manufacturers, no restrictive hardware constraints, maximum reported TDP of 300 W.

| Rank | Processor | Relative Score | Weighted Historical Coverage |
|---:|---|---:|---:|
| 1 | AMD Ryzen 9 5950X | 238.98 | 80% |
| 2 | AMD Ryzen 9 3950X | 209.91 | 100% |
| 3 | AMD Ryzen 9 5900X | 204.64 | 100% |

These are model-based rankings within the project's historical CPU catalog, not current-market buying recommendations. Historical coverage measures the availability of observed benchmarks, not prediction confidence.

## Power BI Dashboards

| Dashboard | Purpose |
|---|---|
| Executive Overview | Dataset statistics, historical benchmark coverage, manufacturer distribution and key results. |
| CPU Recommendations | Interactive workload weights, hardware filters, personalized scores and ranked CPU recommendations. |
| Model Evaluation & Explainability | Model comparison, held-out prediction errors, feature importance and workload ranking validation. |

## Technologies Used

- **Programming:** Python
- **Data processing:** pandas, NumPy
- **Machine learning:** scikit-learn
- **Model persistence:** joblib
- **Data visualization:** Matplotlib, Microsoft Power BI
- **Business intelligence:** DAX
- **Development environment:** VS Code

## Limitations

- The benchmark archive is historical and does not represent the latest CPU market.
- Exact historical benchmark configurations were not independently verified, and measurements may reflect differences in test environments.
- Development and overall workload rankings could not be independently validated because of insufficient complete held-out benchmark observations.
- Reported TDP is a hardware specification, not measured power consumption. CPU price and actual energy usage are not modeled.

## Future Enhancements

- Expand the dataset with newer CPUs and more complete benchmark measurements.
- Incorporate CPU architecture, pricing and measured power consumption.
- Validate recommendations using larger, independent benchmark datasets.
- Develop web and mobile applications for personalized CPU recommendations.

