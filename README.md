# credit-risk-production-ml
End-to-end production-oriented machine learning system for credit risk assessment and loan delinquency prediction.

# Credit Risk Assessment and Loan Delinquency Prediction

## Project Overview

This project develops a mini production-style machine learning system to predict serious loan delinquency within two years using borrower financial and credit-history information.

The project demonstrates the complete machine learning lifecycle, including data validation, exploratory data analysis, data preprocessing, feature engineering, model development, evaluation, model serialization, FastAPI deployment, performance benchmarking, robustness testing and data drift monitoring.

## Problem Statement

To build a machine learning classification system that estimates the risk of a borrower experiencing serious delinquency within the next two years based on historical financial and credit-related attributes.

## Dataset

- Dataset: Give Me Some Credit
- Source: https://www.kaggle.com/c/GiveMeSomeCredit
- Target variable: `SeriousDlqin2yrs`
- Records: 150,000
- Input features: 10

The original dataset is not included in this public repository. Download `cs-training.csv` from the Kaggle source and place it inside the `data/` directory before running the notebooks.

## Project Workflow

1. Data validation
2. Exploratory data analysis
3. Data cleaning and feature engineering
4. Model development and evaluation
5. FastAPI model serving
6. Performance benchmarking, robustness testing and drift monitoring

## Model Results

The selected model was XGBoost.

- Validation PR-AUC: 0.4040
- Test PR-AUC: 0.4015
- Test ROC-AUC: 0.8616
- Test accuracy: 91.89%
- Test precision: 40.74%
- Test recall: 46.81%
- Test F1-score: 43.56%

The decision threshold was selected using validation data.

## API and Performance

The FastAPI application exposes `/health` and `/predict` endpoints.

Stage 6 local benchmark:
- Requests: 200
- Successful requests: 200
- Failed requests: 0
- p50 latency: 8.092 ms
- p95 latency: 10.893 ms
- p99 latency: 14.987 ms
- Throughput: 116.477 requests/second

All seven recorded API robustness tests passed.

## Drift Monitoring

PSI and KS tests were used to compare training and test feature distributions. All ten features showed low PSI drift in this comparison.

A separate synthetic drift experiment demonstrated warning and critical alerts after deliberately shifting selected features. This experiment does not represent real production drift.

## Repository Structure

- `notebooks/` – Six project notebooks
- `serving/` – FastAPI application source code
- `artifacts/` – Model and preprocessing artifacts, where appropriate
- `outputs/` – Evaluation, benchmark and drift results
- `data/` – Dataset download instructions
- `requirements.txt` – Python dependencies

## Reproducibility

Install dependencies using:

```bash
pip install -r requirements.txt
```

Download the dataset from Kaggle, place it in `data/`, and execute the six notebooks in numerical order.

## Limitations

This is an educational ML prototype. Benchmark results were measured using a local Colab API service. No live production deployment or real production drift monitoring was performed. The model should not be used as an automated lending decision system without further validation, governance and fairness assessment.


credit-risk-production-ml/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── data/
│   └── README.md
│
├── notebooks/
│   └── 01_exploratory_analysis.ipynb
│
├── artifacts/
│   ├── best_model.joblib
│   ├── preprocessing_pipeline.joblib
│   └── model_metadata.json
│
├── src/
│   ├── data_pipeline.py
│   ├── train.py
│   ├── evaluate.py
│   └── monitoring.py
│
├── serving/
│   ├── app.py
│   ├── schemas.py
│   └── benchmark.py
│
├── tests/
│   ├── test_preprocessing.py
│   ├── test_model.py
│   └── test_api.py
│
└── reports/
    ├── figures/
    └── benchmark_results.csv

