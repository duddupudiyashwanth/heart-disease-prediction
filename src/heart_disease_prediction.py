"""Heart Disease Prediction: data prep, EDA and model comparison.

Dataset: Heart Failure Prediction (fedesoriano, Kaggle) saved as data/heart.csv
Target column: HeartDisease (1 = heart disease, 0 = normal)

Run:  python src/heart_disease_prediction.py --data data/heart.csv
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    from xgboost import XGBClassifier
except ImportError:  # xgboost is optional; the script still runs without it
    XGBClassifier = None

TARGET = "HeartDisease"
SEED = 42


def load_and_clean(path):
    df = pd.read_csv(path)
    print(f"Loaded {df.shape[0]} rows and {df.shape[1]} columns")
    print("Missing values per column:\n", df.isna().sum().to_string(), "\n")
    # In this dataset a value of 0 for these fields is not physiologically valid,
    # so treat it as missing and impute later (inside the pipeline, to avoid leakage).
    for col in ["Cholesterol", "RestingBP"]:
        if col in df.columns:
            n = int((df[col] == 0).sum())
            df[col] = df[col].replace(0, np.nan)
            print(f"{col}: {n} zero values treated as missing")
    before = len(df)
    df = df.drop_duplicates()
    print(f"Removed {before - len(df)} duplicate rows\n")
    return df


def eda(df, out):
    sns.set_theme(style="whitegrid")
    # target balance
    ax = df[TARGET].value_counts().sort_index().plot(kind="bar", color=["#4C78A8", "#E45756"])
    ax.set_title("Target distribution (0 = no disease, 1 = disease)")
    ax.set_xlabel(TARGET); ax.set_ylabel("Patients")
    plt.tight_layout(); plt.savefig(out / "target_distribution.png", dpi=150); plt.close()
    # correlation of numeric features
    num = df.select_dtypes("number")
    plt.figure(figsize=(7, 5.5))
    sns.heatmap(num.corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0)
    plt.title("Correlation heatmap (numeric features)")
    plt.tight_layout(); plt.savefig(out / "correlation_heatmap.png", dpi=150); plt.close()
    # disease rate by categorical feature
    cats = [c for c in df.select_dtypes(exclude="number").columns]
    fig, axes = plt.subplots(1, len(cats), figsize=(3.6 * len(cats), 3.6), sharey=True)
    for ax, c in zip(np.atleast_1d(axes), cats):
        df.groupby(c)[TARGET].mean().sort_values().plot(kind="bar", ax=ax, color="#4C78A8")
        ax.set_title(c); ax.set_ylabel("Disease rate"); ax.set_xlabel("")
    plt.tight_layout(); plt.savefig(out / "disease_rate_by_category.png", dpi=150); plt.close()


def build_models():
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=SEED),
        "KNN": KNeighborsClassifier(n_neighbors=7),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=SEED),
    }
    if XGBClassifier is not None:
        models["XGBoost"] = XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05,
                                          eval_metric="logloss", random_state=SEED)
    else:
        print("xgboost not installed: skipping XGBoost (pip install xgboost)\n")
    return models


def main(path, outdir):
    out = Path(outdir); out.mkdir(parents=True, exist_ok=True)
    df = load_and_clean(path)
    eda(df, out)

    X, y = df.drop(columns=[TARGET]), df[TARGET]
    num_cols = X.select_dtypes("number").columns.tolist()
    cat_cols = X.select_dtypes(exclude="number").columns.tolist()
    # numeric columns that are really categorical flags (0/1) stay numeric; that is fine for these models
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ])
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    rows, fitted = [], {}
    for name, model in build_models().items():
        pipe = Pipeline([("prep", pre), ("model", model)])
        cv_f1 = cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring="f1").mean()
        pipe.fit(X_tr, y_tr)
        pred = pipe.predict(X_te)
        proba = pipe.predict_proba(X_te)[:, 1]
        rows.append({"Model": name,
                     "Accuracy": accuracy_score(y_te, pred),
                     "Precision": precision_score(y_te, pred),
                     "Recall": recall_score(y_te, pred),
                     "F1": f1_score(y_te, pred),
                     "ROC_AUC": roc_auc_score(y_te, proba),
                     "CV_F1_(train)": cv_f1})
        fitted[name] = (pipe, pred)

    res = pd.DataFrame(rows).sort_values("F1", ascending=False).round(3)
    res.to_csv(out / "model_comparison.csv", index=False)
    print("Test-set results (20% hold-out):\n", res.to_string(index=False))

    res.set_index("Model")[["Accuracy", "Precision", "Recall", "F1"]].plot(kind="bar", figsize=(8, 4.5), rot=15)
    plt.title("Model comparison on hold-out test set"); plt.ylim(0, 1); plt.legend(loc="lower right")
    plt.tight_layout(); plt.savefig(out / "model_comparison.png", dpi=150); plt.close()

    fig, axes = plt.subplots(1, len(fitted), figsize=(3.6 * len(fitted), 3.6))
    for ax, (name, (pipe, pred)) in zip(np.atleast_1d(axes), fitted.items()):
        ConfusionMatrixDisplay.from_predictions(y_te, pred, ax=ax, colorbar=False, cmap="Blues")
        ax.set_title(name)
    plt.tight_layout(); plt.savefig(out / "confusion_matrices.png", dpi=150); plt.close()

    # feature importance from the random forest (readable after one-hot encoding)
    rf_pipe = fitted["Random Forest"][0]
    names = rf_pipe.named_steps["prep"].get_feature_names_out()
    imp = pd.Series(rf_pipe.named_steps["model"].feature_importances_, index=names).sort_values().tail(12)
    imp.plot(kind="barh", figsize=(7, 4.5), color="#4C78A8"); plt.title("Top features (Random Forest)")
    plt.tight_layout(); plt.savefig(out / "feature_importance.png", dpi=150); plt.close()
    print(f"\nSaved tables and charts to {out}/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/heart.csv")
    ap.add_argument("--out", default="outputs")
    a = ap.parse_args()
    main(a.data, a.out)
