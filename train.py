# AI-assisted (ChatGPT), checked by me.
from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_score
from sklearn.metrics import recall_score, f1_score, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from prep import load_raw, clean_customers
import json
import pandas as pd

from pathlib import Path
from sklearn.model_selection import StratifiedKFold, cross_val_score

NUMERIC = [
    "tenure_months",
    "monthly_fee",
    "avg_speed_mbps",
    "outages_last_3m",
    "support_calls_last_3m",
    "late_payments_last_6m",
]

CATEGORICAL = ["plan", "payment_mode"]

FEATURES = NUMERIC + CATEGORICAL

TARGET = "churned"


# AI-assisted (ChatGPT), checked by me.
def split_data(df, features=FEATURES):
    return train_test_split(
        df[features],
        df[TARGET],
        test_size=0.25,
        stratify=df[TARGET],
        random_state=42,
    )

# AI-assisted (ChatGPT), checked by me.
def build_pipeline(model, numeric=NUMERIC, categorical=CATEGORICAL):
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    preprocessor = ColumnTransformer([
        ("num", numeric_pipeline, numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical)
    ])

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

# AI-assisted (ChatGPT), checked by me.
def evaluate(pipe, X_test, y_test):
    pred = pipe.predict(X_test)

    return {
        "accuracy": round(accuracy_score(y_test, pred), 3),
        "precision": round(
            precision_score(y_test, pred, zero_division=0), 3
        ),
        "recall": round(
            recall_score(y_test, pred, zero_division=0), 3
        ),
        "f1": round(
            f1_score(y_test, pred, zero_division=0), 3
        ),
        "confusion": confusion_matrix(
            y_test, pred, labels=[0, 1]
        ).tolist()
    }

# AI-assisted (ChatGPT), checked by me.
def group_report(y_true, y_pred, groups):
    df = pd.DataFrame({
        "actual": list(y_true),
        "predicted": list(y_pred),
        "group": list(groups)
    })

    rows = []

    for group, data in df.groupby("group"):
        rows.append({
            "group": group,
            "customers": len(data),
            "actual_churn_pct": round(
                data["actual"].mean() * 100, 1
            ),
            "predicted_churn_pct": round(
                data["predicted"].mean() * 100, 1
            ),
            "recall": round(
                recall_score(
                    data["actual"],
                    data["predicted"],
                    zero_division=0
                ), 3
            )
        })

    return pd.DataFrame(
        rows,
        columns=[
            "group",
            "customers",
            "actual_churn_pct",
            "predicted_churn_pct",
            "recall"
        ]
    ).set_index("group").sort_index()

# AI-assisted (ChatGPT), checked by me.
def main():
    df = clean_customers(load_raw("data/customers.csv"))

    X_train, X_test, y_train, y_test = split_data(df)

    models = {
        "baseline": DummyClassifier(
            strategy="most_frequent"
        ),
        "logistic": LogisticRegression(
            max_iter=1000
        ),
        "logistic_balanced": LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        ),
        "tree": DecisionTreeClassifier(
            max_depth=4,
            random_state=42
        )
    }

    results = {}
    fitted = {}

    for name, model in models.items():
        pipe = build_pipeline(model)
        pipe.fit(X_train, y_train)

        fitted[name] = pipe
        results[name] = evaluate(pipe, X_test, y_test)

        print(f"{name}: {results[name]}")

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    scores = cross_val_score(
        fitted["logistic_balanced"],
        X_train,
        y_train,
        cv=cv,
        scoring="f1"
    )

    print(f"CV F1: {scores.mean():.3f} ± {scores.std():.3f}")

    leakage_features = FEATURES + ["final_bill_raised"]
    leakage_categorical = CATEGORICAL + ["final_bill_raised"]

    LX_train, LX_test, Ly_train, Ly_test = split_data(
        df, leakage_features
    )

    leakage_pipe = build_pipeline(
        LogisticRegression(max_iter=1000),
        categorical=leakage_categorical
    )

    leakage_pipe.fit(LX_train, Ly_train)

    results["leakage"] = evaluate(
        leakage_pipe, LX_test, Ly_test
    )

    print(f"leakage: {results['leakage']}")

    pred = fitted["logistic_balanced"].predict(X_test)
    groups = df.loc[X_test.index, "area_type"]

    fairness = group_report(y_test, pred, groups)

    print("\nFairness report:")
    print(fairness.to_string())

    out = Path("out")
    out.mkdir(exist_ok=True)

    with open(out / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4)

    return 0


if __name__ == "__main__":
    main()