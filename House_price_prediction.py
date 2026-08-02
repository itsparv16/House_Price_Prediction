"""Train a leakage-safe linear regression model for Indian house prices.

Dataset: https://www.kaggle.com/datasets/rahman03/house-price-dataset-india
Run: python house_price_linear_regression.py
Or:  python house_price_linear_regression.py --csv path/to/data.csv
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

DATASET_HANDLE = "rahman03/house-price-dataset-india"
RANDOM_STATE = 42


def parse_number(value: object) -> float:
    """Convert values such as '1,200 sq ft' or '₹ 45,00,000' to floats."""
    if pd.isna(value):
        return np.nan
    text = str(value).lower().replace(",", "")
    match = re.search(r"[-+]?\d*\.?\d+", text)
    return float(match.group()) if match else np.nan


def get_data(csv_path: str | None) -> pd.DataFrame:
    if csv_path:
        return pd.read_csv(csv_path)

    try:
        import kagglehub
    except ImportError as exc:
        raise SystemExit("Install dependencies first: pip install -r requirements.txt") from exc

    directory = Path(kagglehub.dataset_download(DATASET_HANDLE))
    csv_files = list(directory.rglob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV was downloaded from {DATASET_HANDLE}.")
    return pd.read_csv(csv_files[0])


def clean_data(raw: pd.DataFrame) -> pd.DataFrame:
    """Normalize expected Kaggle columns and remove unusable/outlier observations."""
    df = raw.copy()
    df.columns = [str(col).strip().lower().replace(" ", "") for col in df.columns]
    required = {"bhk", "propertytype", "location", "sqft", "totalprice"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Dataset schema differs; required columns missing: {sorted(missing)}")

    for column in ("bhk", "sqft", "totalprice"):
        df[column] = df[column].map(parse_number)
    for column in ("propertytype", "location"):
        df[column] = df[column].astype("string").str.strip().replace("", pd.NA)

    # Price per square foot is intentionally not used: totalprice = sqft * pricepersqft.
    df = df.dropna(subset=["totalprice"])
    df = df[(df["totalprice"] > 0) & (df["sqft"] > 0) & (df["bhk"] > 0)]
    # Remove the extreme 1% at either end of price; this makes OLS less sensitive to bad listings.
    lower, upper = df["totalprice"].quantile([0.01, 0.99])
    return df[df["totalprice"].between(lower, upper)].copy()


def build_pipeline() -> Pipeline:
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median"))])
    categorical = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("one_hot", OneHotEncoder(handle_unknown="ignore", min_frequency=5)),
        ]
    )
    features = ColumnTransformer(
        [("numeric", numeric, ["bhk", "sqft"]), ("categorical", categorical, ["propertytype", "location"])]
    )
    return Pipeline([("features", features), ("model", LinearRegression())])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", help="Optional local CSV; skips Kaggle download.")
    parser.add_argument("--output-dir", default="model_output")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    df = clean_data(get_data(args.csv))
    feature_columns = ["bhk", "sqft", "propertytype", "location"]
    X, y = df[feature_columns], np.log1p(df["totalprice"])
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=RANDOM_STATE)

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)
    predicted_price = np.expm1(pipeline.predict(X_test))
    actual_price = np.expm1(y_test)
    metrics = {
        "rows_after_cleaning": int(len(df)),
        "test_rows": int(len(X_test)),
        "r2_log_price": round(float(r2_score(y_test, pipeline.predict(X_test))), 4),
        "mae_inr": round(float(mean_absolute_error(actual_price, predicted_price)), 2),
        "rmse_inr": round(float(mean_squared_error(actual_price, predicted_price) ** 0.5), 2),
        "features": feature_columns,
        "excluded_leakage_feature": "pricepersqft",
    }
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    pd.DataFrame({"actual_price_inr": actual_price, "predicted_price_inr": predicted_price}).to_csv(
        output_dir / "test_predictions.csv", index=False
    )

    # Refit using all cleaned records for the deployable artifact after holdout evaluation.
    final_model = build_pipeline().fit(X, y)
    joblib.dump(final_model, output_dir / "house_price_linear_model.joblib")
   # print(json.dumps(metrics, indent=2))
   # print(f"Saved model and evaluation files to: {output_dir.resolve()}")

      # -----------------------------
    # House Price Prediction
    # -----------------------------

    print("\n----- House Price Prediction -----")

    bhk = int(input("Enter BHK: "))
    sqft = float(input("Enter Square Feet: "))
    propertytype = input("Enter Property Type (Apartment/Villa/House): ")
    location = input("Enter Location: ")

    sample = pd.DataFrame({
        "bhk": [bhk],
        "sqft": [sqft],
        "propertytype": [propertytype],
        "location": [location]
    })

    predicted_price = np.expm1(final_model.predict(sample))[0]

    print(f"\nPredicted House Price: ₹{predicted_price:,.2f}")


if __name__ == "__main__":
    main()
     
