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
│   ├── 01_data_validation.ipynb
│   ├── 02_eda.ipynb
│   └── 03_model_development.ipynb
│
├── src/
│   ├── __init__.py
│   ├── data_pipeline.py
│   ├── train.py
│   ├── evaluate.py
│   └── monitoring.py
│
├── artifacts/
│   └── model_metadata.json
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
