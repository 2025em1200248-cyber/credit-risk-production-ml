# Credit Risk Assessment and Loan Delinquency Prediction

## 1. Project Overview

This project focuses on designing and developing a mini production-style machine learning system to predict serious loan delinquency within two years.

The project demonstrates the end-to-end machine learning lifecycle, from data validation and exploratory data analysis to model development, deployment, API testing, performance benchmarking and data drift monitoring.

**Project Domain:** Banking, Financial Services and Insurance (BFSI)

**Project Type:** Binary Classification

**Target Variable:** `SeriousDlqin2yrs`

## 2. Problem Statement

To develop a machine learning classification system that estimates the likelihood of a borrower experiencing serious delinquency within the next two years using historical financial and credit-related attributes.

The system aims to demonstrate how machine learning models can support credit risk assessment through data-driven risk predictions.

## 3. Dataset Description

**Dataset:** Give Me Some Credit

**Source:** https://www.kaggle.com/c/GiveMeSomeCredit

**Dataset File:** `cs-training.csv`

**Total Records:** 150,000

**Input Features:** 10

**Target Variable:** `SeriousDlqin2yrs`

The dataset contains borrower-related financial and credit history information, including:

- RevolvingUtilizationOfUnsecuredLines
- age
- NumberOfTime30-59DaysPastDueNotWorse
- DebtRatio
- MonthlyIncome
- NumberOfOpenCreditLinesAndLoans
- NumberOfTimes90DaysLate
- NumberRealEstateLoansOrLines
- NumberOfTime60-89DaysPastDueNotWorse
- NumberOfDependents

The original dataset is not included in this public repository. Download it from the Kaggle source and place it inside the `data/` directory.

## 4. Project Workflow

The project is organized into six stages:

### Stage 1: Data Validation
- Dataset loading and structural validation
- Data type and shape inspection
- Missing value and duplicate checks
- Target variable validation

### Stage 2: Exploratory Data Analysis
- Target class distribution
- Missing value analysis
- Feature distributions
- Outlier analysis
- Correlation analysis
- Relationship between borrower characteristics and delinquency

### Stage 3: Data Cleaning and Feature Engineering
- Stratified train, validation and test splitting
- Missing value imputation
- Missingness indicators
- Robust scaling
- Leakage prevention
- Preprocessing pipeline serialization

### Stage 4: Model Development and Evaluation
- Dummy baseline
- Logistic Regression
- Random Forest
- XGBoost
- LightGBM
- Class imbalance handling
- Model comparison using PR-AUC and ROC-AUC
- Validation-based threshold selection
- Final test evaluation

### Stage 5: Model Serving using FastAPI
- Model and preprocessing artifact loading
- FastAPI application development
- Health check endpoint
- Prediction endpoint
- Input validation and error handling

### Stage 6: Performance Benchmarking and Drift Monitoring
- API latency benchmarking
- Throughput measurement
- Robustness testing
- Population Stability Index (PSI)
- Kolmogorov–Smirnov (KS) test
- Synthetic drift simulation
- Production monitoring proposal

## 5. Model Performance

XGBoost was selected as the final model based on its validation PR-AUC.

### Validation Model Comparison

| Model | PR-AUC | ROC-AUC |
|---|---:|---:|
| XGBoost | 0.4040 | 0.8699 |
| LightGBM | 0.3961 | 0.8669 |
| Random Forest | 0.3820 | 0.8645 |
| Logistic Regression | 0.3137 | 0.8019 |
| Dummy Baseline | 0.0668 | 0.5000 |

### Final Test Results

| Metric | Result |
|---|---:|
| Accuracy | 91.89% |
| Precision | 40.74% |
| Recall | 46.81% |
| F1-score | 43.56% |
| PR-AUC | 0.4015 |
| ROC-AUC | 0.8616 |

**Selected Decision Threshold:** 0.792035

PR-AUC was used as the primary selection metric because the target variable is imbalanced.

## 6. Model Serving and API

The selected model was serialized and integrated into a FastAPI application.

The API provides the following endpoints:

- `GET /health` – Checks application and model readiness.
- `POST /predict` – Accepts borrower features and returns the predicted class, delinquency score and decision threshold.

The API was tested with valid and invalid borrower inputs.

## 7. Performance Benchmarking

The API was benchmarked using 200 borrower prediction requests against the local FastAPI service.

| Metric | Result |
|---|---:|
| Total Requests | 200 |
| Successful Requests | 200 |
| Failed Requests | 0 |
| p50 Latency | 8.092 ms |
| p95 Latency | 10.893 ms |
| p99 Latency | 14.987 ms |
| Mean Latency | 8.576 ms |
| Throughput | 116.477 requests/second |

These measurements represent a sequential local benchmark in Google Colab, not a production deployment benchmark.

## 8. Robustness Testing

Seven API validation scenarios were tested.

All seven tests passed, including:

- Valid borrower input
- Optional fields with null values
- Optional fields omitted
- Negative age
- Unexpected input feature
- Missing required feature
- Incorrect age data type

## 9. Data Drift Monitoring

Feature drift was evaluated using PSI and the KS test.

The training dataset was used as the reference distribution and the held-out test dataset as the comparison distribution.

All ten features were classified as low drift based on the project's PSI thresholds.

A separate synthetic drift experiment introduced deliberate changes to selected features to demonstrate the monitoring logic.

The synthetic experiment is not actual production drift.

## 10. Repository Structure

```text
credit-risk-production-ml/
│
├── notebooks/
│   ├── 01_credit_risk_data_validation.ipynb
│   ├── 02_exploratory_data_analysis.ipynb
│   ├── 03_data_cleaning_feature_engineering.ipynb
│   ├── 04_model_development_evaluation.ipynb
│   ├── 05_model_serving_fastapi.ipynb
│   └── 06_performance_benchmarking_drift_monitoring.ipynb
│
├── serving/
│   └── app.py
│
├── artifacts/
│   ├── best_model.joblib
│   ├── preprocessor.joblib
│   └── model_metadata.json
│
├── outputs/
│   ├── benchmark_summary.csv
│   ├── benchmark_summary.json
│   ├── benchmark_request_latencies.csv
│   ├── robustness_test_results.csv
│   ├── drift_monitoring_results.csv
│   └── simulated_drift_results.csv
│
├── data/
│   └── README.md
│
├── requirements.txt
├── .gitignore
└── README.md
```

## 11. Installation and Execution

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/credit-risk-production-ml.git
cd credit-risk-production-ml
```

Install the required libraries:

```bash
pip install -r requirements.txt
```

Download the Give Me Some Credit dataset from Kaggle and place `cs-training.csv` in the `data/` directory.

Execute the six notebooks in numerical order.

To start the FastAPI application after the model artifacts have been generated:

```bash
uvicorn serving.app:app --host 127.0.0.1 --port 8000
```

The exact application import path and artifact paths may need to be adjusted to match the repository layout.

## 12. Limitations

- The project uses a historical competition dataset.
- API performance was measured locally in Google Colab.
- No permanent public production deployment was performed.
- Drift monitoring was demonstrated using training, test and synthetic data rather than live production traffic.
- The model requires further fairness, calibration, business-impact and external validation before consequential lending use.

## 13. Conclusion

This project demonstrates an end-to-end machine learning prototype for credit risk assessment, covering data preparation, model development, evaluation, API serving, performance benchmarking, robustness testing and drift monitoring.

The final XGBoost model achieved a test PR-AUC of 0.4015 and ROC-AUC of 0.8616. The FastAPI service successfully completed all 200 benchmark requests, and all seven robustness tests passed.

The implementation provides a foundation for understanding how a machine learning model can be developed and integrated into a production-oriented workflow.
