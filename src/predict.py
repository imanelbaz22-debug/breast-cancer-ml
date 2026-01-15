import argparse
import json
import joblib
import numpy as np

def main():
    parser = argparse.ArgumentParser(description="Predict breast cancer diagnosis (0=Benign, 1=Malignant)")
    parser.add_argument("--model", default="models/logistic_regression.joblib", help="Path to saved model")
    parser.add_argument("--features", required=True, help='JSON list of 30 features in correct order (WDBC)')
    args = parser.parse_args()

    model = joblib.load(args.model)
    x = np.array(json.loads(args.features), dtype=float).reshape(1, -1)

    pred = model.predict(x)[0]
    proba = model.predict_proba(x)[0, 1] if hasattr(model, "predict_proba") else None

    print(f"Prediction: {pred} (0=Benign, 1=Malignant)")
    if proba is not None:
        print(f"Probability malignant: {proba:.4f}")

if __name__ == "__main__":
    main()
