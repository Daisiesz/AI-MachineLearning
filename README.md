# Project: Predicting Disease Outbreaks (SDG 3)

## Objective
End-to-end ML system to identify region clusters and predict disease outbreak risk.

## Data
Place your CSV dataset in `data/your_dataset.csv`. Recommended datasets: Dengue datasets on Kaggle or WHO GHO. Update `code/train.py` args with actual column names.

## Setup (Windows)
1. Open PowerShell in project root:
   cd "c:\Users\USER\Documents\AI_4_SE\AI-MachineLearning"
2. Create env and install:
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r code\requirements.txt

## Run training (example)
python code\train.py --data_path data\your_dataset.csv --group_col region --cases_col cases --numeric_cols temperature,precipitation,pop_density --categorical_cols region --rolling_cols temperature --cluster_features temperature,precipitation,pop_density --n_clusters 4

This script will output classification reports and save a model file.

## Deliverables to produce
- code/main.ipynb (EDA + notebook narrative)
- code/preprocess.py (this file)
- code/train.py (this file)
- report/summary_report.pdf (one-page)
- README screenshot(s)
