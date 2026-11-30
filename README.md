# credit-risk-production-ml
End-to-end production-oriented machine learning system for credit risk assessment and loan delinquency prediction.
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

