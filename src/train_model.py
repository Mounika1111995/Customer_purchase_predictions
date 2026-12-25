
from pathlib import Path
import json
import joblib
import pandas as pd

from ucimlrepo import fetch_ucirepo
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_validate,
    GridSearchCV
)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    classification_report,
    confusion_matrix
)

# Project directories
ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42


# --------------------------------------------------
# 1. LOAD DATA
# --------------------------------------------------

def load_dataset():
    dataset = fetch_ucirepo(id=468)

    X = dataset.data.features.copy()
    y = dataset.data.targets["Revenue"].copy()

    df = X.copy()
    df["Revenue"] = y

    return df


# --------------------------------------------------
# 2. CLEAN DATA
# --------------------------------------------------

def prepare_data(df):
    df = df.copy()

    df["Revenue"] = (
        df["Revenue"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map({"true": 1, "false": 0})
    )

    if df["Revenue"].isna().any():
        raise ValueError("Unexpected target labels found.")

    y = df.pop("Revenue").astype(int)
    X = df.copy()

    categorical_features = [
        "Month",
        "OperatingSystems",
        "Browser",
        "Region",
        "TrafficType",
        "VisitorType",
        "Weekend"
    ]

    for column in categorical_features:
        X[column] = X[column].astype("string")

    numeric_features = [
        column
        for column in X.columns
        if column not in categorical_features
    ]

    return X, y, numeric_features, categorical_features


# --------------------------------------------------
# 3. BUILD PREPROCESSING PIPELINE
# --------------------------------------------------

def build_preprocessor(numeric_features, categorical_features):

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features)
    ])

    return preprocessor


# --------------------------------------------------
# 4. TRAIN AND EVALUATE MODELS
# --------------------------------------------------

def main():

    print("Loading dataset...")

    df = load_dataset()

    print("Dataset shape:", df.shape)
    print("\nMissing values:", df.isnull().sum().sum())
    print("Duplicate rows:", df.duplicated().sum())

    X, y, numeric_features, categorical_features = prepare_data(df)

    print("\nTarget distribution:")
    print(y.value_counts())
    print("\nTarget percentage:")
    print((y.value_counts(normalize=True) * 100).round(2))

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y
    )

    print("\nTraining shape:", X_train.shape)
    print("Testing shape:", X_test.shape)

    preprocessor = build_preprocessor(
        numeric_features,
        categorical_features
    )

    # Classification algorithms
    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=RANDOM_STATE
        ),

        "Decision Tree": DecisionTreeClassifier(
            class_weight="balanced",
            random_state=RANDOM_STATE
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=1
        ),

        "Extra Trees": ExtraTreesClassifier(
            n_estimators=200,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=1
        )
    }

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    scoring = {
        "average_precision": "average_precision",
        "roc_auc": "roc_auc",
        "f1": "f1",
        "recall": "recall",
        "precision": "precision",
        "accuracy": "accuracy"
    }

    results = []

    print("\nComparing classification models...")

    for name, classifier in models.items():

        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", classifier)
        ])

        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=-1
        )

        row = {"Model": name}

        for metric in scoring:
            row[metric] = scores[
                f"test_{metric}"
            ].mean()

        results.append(row)

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        "average_precision",
        ascending=False
    )

    print("\nModel comparison:")
    print(results_df.to_string(index=False))

    results_df.to_csv(
        REPORT_DIR / "model_comparison.csv",
        index=False
    )

    # Tune Random Forest
    print("\nTuning Random Forest...")

    rf_pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=1
        ))
    ])

    param_grid = {
        "classifier__n_estimators": [100, 200],
        "classifier__max_depth": [None, 15],
        "classifier__min_samples_split": [2, 5],
        "classifier__min_samples_leaf": [1, 2]
    }

    grid_search = GridSearchCV(
        estimator=rf_pipeline,
        param_grid=param_grid,
        scoring="average_precision",
        cv=cv,
        n_jobs=-1,
        verbose=1,
        refit=True
    )

    grid_search.fit(X_train, y_train)

    best_model = grid_search.best_estimator_

    print("\nBest parameters:")
    print(grid_search.best_params_)

    # Final evaluation on the held-out test set
    y_pred = best_model.predict(X_test)
    y_prob = best_model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": float(
            accuracy_score(y_test, y_pred)
        ),
        "precision": float(
            precision_score(y_test, y_pred, zero_division=0)
        ),
        "recall": float(
            recall_score(y_test, y_pred, zero_division=0)
        ),
        "f1_score": float(
            f1_score(y_test, y_pred, zero_division=0)
        ),
        "roc_auc": float(
            roc_auc_score(y_test, y_prob)
        ),
        "average_precision": float(
            average_precision_score(y_test, y_prob)
        ),
        "best_cv_average_precision": float(
            grid_search.best_score_
        ),
        "best_params": grid_search.best_params_
    }

    print("\nFinal test metrics:")

    for name, value in metrics.items():
        print(f"{name}: {value}")

    print("\nClassification report:")

    report = classification_report(
        y_test,
        y_pred,
        target_names=["No Purchase", "Purchase"],
        zero_division=0
    )

    print(report)

    print("\nConfusion matrix:")
    print(confusion_matrix(y_test, y_pred))

    # Save the complete fitted pipeline
    joblib.dump(
        best_model,
        MODEL_DIR / "best_model.joblib"
    )

    # Save evaluation results
    with open(
        REPORT_DIR / "model_metrics.txt",
        "w",
        encoding="utf-8"
    ) as file:

        file.write("Customer Purchase Intention Prediction\n")
        file.write("=" * 45 + "\n\n")

        for name, value in metrics.items():
            file.write(f"{name}: {value}\n")

        file.write("\nClassification Report:\n")
        file.write(report)

    with open(
        REPORT_DIR / "model_metrics.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(metrics, file, indent=2, default=str)

    print("\nModel saved successfully.")
    print("Model path:", MODEL_DIR / "best_model.joblib")
    print("Reports saved in:", REPORT_DIR)


if __name__ == "__main__":
    main()
