from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "pima.csv"
OUT_PATH = ROOT / "artifacts" / "model.joblib"


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    target = "outcome"

    X = df.drop(columns=[target])
    y = df[target].astype(int)

    numeric_features = list(X.columns)

    # Pima dataset uses 0 as "missing" for some fields; treat those as missing.
    zero_as_missing = {"glucose", "blood_pressure", "skin_thickness", "insulin", "bmi"}
    X = X.copy()
    for c in zero_as_missing.intersection(set(numeric_features)):
        X.loc[X[c] == 0, c] = pd.NA

    pre = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_features,
            )
        ],
        remainder="drop",
    )

    clf = LogisticRegression(max_iter=2000)
    model = Pipeline(steps=[("pre", pre), ("clf", clf)])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model.fit(X_train, y_train)

    proba = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, proba)
    print(f"Test ROC-AUC: {auc:.4f}")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "feature_names": numeric_features,
            "roc_auc_test": float(auc),
        },
        OUT_PATH,
    )
    print(f"Saved: {OUT_PATH}")


if __name__ == "__main__":
    main()

