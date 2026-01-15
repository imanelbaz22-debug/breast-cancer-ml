# Breast Cancer Classification (Wisconsin Diagnostic Dataset)

Built and evaluated Logistic Regression and Random Forest models on the Wisconsin Diagnostic Breast Cancer (WDBC) dataset, achieving ROC-AUC up to 0.996 with strong interpretability and deployment-ready model serialization.

## Overview
This project builds a machine learning pipeline to classify breast tumors as **benign** or **malignant** using the Wisconsin Diagnostic Breast Cancer dataset.  
Two models were trained and compared: **Logistic Regression** and **Random Forest** using accuracy, ROC-AUC, confusion matrices, ROC curves, and feature importance.

## Dataset
- Source: UCI Machine Learning Repository (WDBC)
- Target: `diagnosis`
  - `B` (Benign) → 0  
  - `M` (Malignant) → 1  

## Project Structure
breast-cancer-ml/
├── models/ # Saved trained models (.joblib)
├── notebooks/ # Development notebooks
│ └── 01_load_and_inspect.ipynb
├── reports/ # Figures for portfolio
│ ├── class_balance.png
│ ├── roc_curve_lr.png
│ └── feature_importance_rf.png
├── src/ # Inference script
│ └── predict.py
├── requirements.txt
└── README.md


## Models Used
- Logistic Regression  
- Random Forest Classifier  

## Results (Test Set)

| Model | Accuracy | ROC-AUC |
|------|----------|---------|
| Logistic Regression | 0.9649 | 0.9960 |
| Random Forest | 0.9737 | 0.9931 |

## Confusion Matrices & ROC Curves
ROC curves show strong class separability (AUC ≈ 1.0).

### ROC Curve – Logistic Regression
![ROC Curve](reports/roc_curve_lr.png)

### Class Balance
![Class Balance](reports/class_balance.png)

## Feature Insights
Random Forest feature importance highlighted strong predictors such as:
- `perimeter_worst`
- `radius_worst`
- `area_worst`
- `concave_points_worst`
- `concave_points_mean`
### Random Forest Feature Importance
![Random Forest Feature Importance](reports/feature_importance_rf.png)


These features relate to tumor size and boundary irregularity, aligning with clinical intuition.

## Saved Models
Trained models are exported using `joblib`:
- `models/logistic_regression.joblib`
- `models/random_forest.joblib`

## How to Run

### 1. Create virtual environment
```bash
python3 -m venv venv
source venv/bin/activate



2. install dependecies 
pip install -r requirements.txt

3. run the notebook 
jupyter notebook notebooks/01_load_and_inspect.ipynb

Inference (Make a Prediction)
python src/predict.py

Output:
0 → Benign
1 → Malignant
