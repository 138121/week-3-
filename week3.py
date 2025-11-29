# src/main.py
"""
Gradient Boosting for disease diagnosis using sklearn's breast cancer dataset.
Includes: data loading, EDA (light), split, model, CV, evaluation, feature importances.
Run: python src/main.py
"""

import json
from typing import Tuple, Dict, Any, List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, RocCurveDisplay
)


# -------------------------
# EDA
# -------------------------
def load_dataset() -> Tuple[pd.DataFrame, pd.Series]:
    data = load_breast_cancer()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = pd.Series(data.target, name="target")
    return X, y


def quick_eda(X: pd.DataFrame, y: pd.Series) -> None:
    print("=== EDA ===")
    print("Shape:", X.shape)
    print("Feature types:\n", X.dtypes.value_counts())
    print("Class balance:", y.value_counts(normalize=True).round(3).to_dict())
    print("Missing values per column:\n", X.isna().sum())

    # Save purposeful visuals
    plt.figure(figsize=(6, 4))
    y.value_counts().plot(kind="bar", color=["#4c78a8", "#f58518"])
    plt.title("Class counts (0=benign, 1=malignant)")
    plt.tight_layout()
    plt.savefig("figures/class_counts.png")
    plt.close()

    plt.figure(figsize=(6, 4))
    X["mean radius"].hist(bins=30, color="#4c78a8")
    plt.title("Distribution: mean radius")
    plt.tight_layout()
    plt.savefig("figures/hist_mean_radius.png")
    plt.close()

    # Simple correlation for top-variance features
    top_cols = X.var().sort_values(ascending=False).head(10).index
    corr = X[top_cols].corr()
    plt.figure(figsize=(6, 5))
    plt.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    plt.xticks(range(len(top_cols)), top_cols, rotation=90)
    plt.yticks(range(len(top_cols)), top_cols)
    plt.colorbar()
    plt.title("Correlation (top-variance features)")
    plt.tight_layout()
    plt.savefig("figures/corr_top10.png")
    plt.close()


# -------------------------
# Preprocessing
# -------------------------
def split_data(
    X: pd.DataFrame, y: pd.Series, test_size: float = 0.2, random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    return train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )


# -------------------------
# Model
# -------------------------
def build_gbm_model() -> GradientBoostingClassifier:
    # Justified defaults for tabular medical classification
    return GradientBoostingClassifier(
        n_estimators=200,        # more stages + lower LR for smoother learning
        learning_rate=0.05,     # shrinkage to reduce overfitting
        max_depth=3,            # shallow trees standard in GBM
        subsample=0.8,          # stochastic boosting for generalization
        random_state=42,        # reproducibility
        n_iter_no_change=10,    # early stopping
        validation_fraction=0.1
    )


def get_params_summary() -> Dict[str, Any]:
    return {
        "n_estimators": 200,
        "learning_rate": 0.05,
        "max_depth": 3,
        "subsample": 0.8,
        "random_state": 42,
        "early_stopping": {"n_iter_no_change": 10, "validation_fraction": 0.1},
    }


# -------------------------
# Evaluation & Interpretation
# -------------------------
def evaluate_holdout(model, X_test, y_test) -> Dict[str, Any]:
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred)),
        "recall": float(recall_score(y_test, y_pred)),
        "f1": float(f1_score(y_test, y_pred)),
        "roc_auc": float(roc_auc_score(y_test, y_prob)),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
    }

    # Optional: save ROC curve for PPT
    RocCurveDisplay.from_predictions(y_test, y_prob)
    plt.title("ROC Curve (Hold-out)")
    plt.tight_layout()
    plt.savefig("figures/roc_curve.png")
    plt.close()

    return metrics


def evaluate_cv(model, X_train, y_train, cv_splits: int = 5) -> Dict[str, Any]:
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=42)
    acc = cross_val_score(model, X_train, y_train, cv=cv, scoring="accuracy")
    f1 = cross_val_score(model, X_train, y_train, cv=cv, scoring="f1")
    roc = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc")
    return {
        "cv_accuracy_mean": float(np.mean(acc)),
        "cv_accuracy_std": float(np.std(acc)),
        "cv_f1_mean": float(np.mean(f1)),
        "cv_f1_std": float(np.std(f1)),
        "cv_roc_auc_mean": float(np.mean(roc)),
        "cv_roc_auc_std": float(np.std(roc)),
    }


def top_feature_importances(model, feature_names: List[str], top_k: int = 10):
    importances = model.feature_importances_
    order = np.argsort(importances)[::-1][:top_k]
    return [(feature_names[i], float(importances[i])) for i in order]


# -------------------------
# Main
# -------------------------
def main():
    # Create figures directory if missing
    import os
    os.makedirs("figures", exist_ok=True)

    # Load + EDA
    X, y = load_dataset()
    quick_eda(X, y)

    # Split
    X_train, X_test, y_train, y_test = split_data(X, y, test_size=0.2, random_state=42)

    # Model
    model = build_gbm_model()

    # Fit
    model.fit(X_train, y_train)

    # CV on training set (sanity-check stability)
    cv_metrics = evaluate_cv(build_gbm_model(), X_train, y_train, cv_splits=5)

    # Hold-out evaluation
    holdout_metrics = evaluate_holdout(model, X_test, y_test)

    # Feature importance
    top_features = top_feature_importances(model, list(X.columns), top_k=10)

    # Results (useful for README/PPT)
    results = {
        "params": get_params_summary(),
        "cv_metrics": cv_metrics,
        "holdout_metrics": holdout_metrics,
        "top_features": top_features,
        "class_balance": y.value_counts(normalize=True).round(3).to_dict(),
    }
    print(json.dumps(results, indent=2))

    # Stakeholder-friendly note on imbalance/threshold
    pos_ratio = results["class_balance"].get(1, 0.0)
    if pos_ratio < 0.4 or pos_ratio > 0.6:
        print("Note: Class imbalance present. Consider threshold tuning or PR AUC.")

    # Brief interpretation example (plain English)
    print("\nTop predictors (importance):")
    for name, imp in top_features:
        print(f"- {name}: {imp:.4f}")
    print("\nInterpretation: Higher values of certain morphology measures (e.g., radius, texture, concavity) "
          "are associated with malignancy risk. We use probabilities and a default 0.5 threshold; in clinical "
          "settings, raising recall may warrant lowering the threshold after consultation.")


if __name__ == "__main__":
    main()
