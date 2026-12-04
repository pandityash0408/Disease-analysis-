import json
import os
import time

import joblib
import matplotlib
matplotlib.use("Agg")  # Saves charts without opening pop-up windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

# 1. Setup folders
DATA_PATH = os.path.join("ml", "parkinsons.csv")
ARTIFACTS_DIR = os.path.join("ml", "artifacts")
CHARTS_DIR = os.path.join("ml", "charts")
os.makedirs(ARTIFACTS_DIR, exist_ok=True)
os.makedirs(CHARTS_DIR, exist_ok=True)

# 2. Load data and separate inputs (X) from target answer (y)
df = pd.read_csv(DATA_PATH)
feature_names = [col for col in df.columns if col not in ("name", "status")]
X = df[feature_names]
y = df["status"]

# 3. Stratified 80/20 Train-Test Split (keeps the same 75%/25% class ratio in both sets)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# 4. Feature Scaling (fit ONLY on training data to avoid data leakage)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 5. Define Baseline + 5 Required ML Models & Hyperparameter Grids
cv_strategy = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

model_configs = {
    "Baseline (Majority)": {
        "model": DummyClassifier(strategy="most_frequent"),
        "params": {},
    },
    "Decision Tree": {
        "model": DecisionTreeClassifier(random_state=42),
        "params": {
            "max_depth": [3, 5, 7, None],
            "min_samples_split": [2, 5, 10],
        },
    },
    "KNN": {
        "model": KNeighborsClassifier(),
        "params": {
            "n_neighbors": [3, 5, 7, 9],
            "weights": ["uniform", "distance"],
        },
    },
    "SVM": {
        "model": SVC(probability=True, random_state=42),
        "params": {
            "C": [0.1, 1, 10, 50],
            "kernel": ["rbf", "linear"],
            "gamma": ["scale", "auto"],
        },
    },
    "Random Forest": {
        "model": RandomForestClassifier(random_state=42),
        "params": {
            "n_estimators": [100, 200],
            "max_depth": [5, 10, None],
            "min_samples_split": [2, 5],
        },
    },
    "XGBoost": {
        "model": XGBClassifier(eval_metric="logloss", random_state=42),
        "params": {
            "n_estimators": [100, 200],
            "max_depth": [3, 5, 7],
            "learning_rate": [0.05, 0.1, 0.2],
        },
    },
}

results = []
trained_models = {}
roc_data = {}
conf_matrices = {}

print("Training and tuning models (this takes ~10-20 seconds)...\n")

for name, cfg in model_configs.items():
    start_time = time.perf_counter()

    if cfg["params"]:
        search = GridSearchCV(
            estimator=cfg["model"],
            param_grid=cfg["params"],
            scoring="f1",
            cv=cv_strategy,
            n_jobs=-1,
        )
        search.fit(X_train_scaled, y_train)
        best_estimator = search.best_estimator_
        best_params = search.best_params_
    else:
        best_estimator = cfg["model"]
        best_estimator.fit(X_train_scaled, y_train)
        best_params = {"strategy": "most_frequent"}

    elapsed_sec = round(time.perf_counter() - start_time, 4)

    # Evaluate on unseen test data
    y_pred = best_estimator.predict(X_test_scaled)
    y_prob = best_estimator.predict_proba(X_test_scaled)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    auc = roc_auc_score(y_test, y_prob)

    trained_models[name] = best_estimator
    conf_matrices[name] = confusion_matrix(y_test, y_pred)
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_data[name] = (fpr, tpr, auc)

    results.append(
        {
            "model": name,
            "accuracy": round(acc * 100, 2),
            "precision": round(prec * 100, 2),
            "recall": round(rec * 100, 2),
            "f1_score": round(f1 * 100, 2),
            "roc_auc": round(auc * 100, 2),
            "train_time_sec": elapsed_sec,
            "best_params": best_params,
        }
    )

# 6. Print Comparison Table & Pick the Best Real ML Model
results_df = pd.DataFrame(results)
print("=== MODEL COMPARISON TABLE (Test Set %) ===")
print(
    results_df[
        ["model", "accuracy", "precision", "recall", "f1_score", "roc_auc", "train_time_sec"]
    ].to_string(index=False)
)

ml_only_df = results_df[results_df["model"] != "Baseline (Majority)"]
best_row = ml_only_df.sort_values(by=["f1_score", "roc_auc"], ascending=False).iloc[0]
best_model_name = best_row["model"]
best_model = trained_models[best_model_name]

baseline_row = results_df[results_df["model"] == "Baseline (Majority)"].iloc[0]
f1_gain = round(best_row["f1_score"] - baseline_row["f1_score"], 2)
auc_gain = round(best_row["roc_auc"] - baseline_row["roc_auc"], 2)

print(f"\n=== WINNING MODEL: {best_model_name} ===")
print(f"Best Hyperparameters: {best_row['best_params']}")
print(f"F1-Score Improvement over Baseline : +{f1_gain} percentage points")
print(f"ROC-AUC Improvement over Baseline  : +{auc_gain} percentage points")

# 7. Save Artifacts for Backend API
joblib.dump(best_model, os.path.join(ARTIFACTS_DIR, "best_model.pkl"))
joblib.dump(scaler, os.path.join(ARTIFACTS_DIR, "scaler.pkl"))

with open(os.path.join(ARTIFACTS_DIR, "feature_names.json"), "w") as f:
    json.dump(feature_names, f, indent=2)

with open(os.path.join(ARTIFACTS_DIR, "model_comparison.json"), "w") as f:
    json.dump(
        {
            "best_model": best_model_name,
            "f1_improvement_over_baseline": f1_gain,
            "roc_auc_improvement_over_baseline": auc_gain,
            "models": results,
        },
        f,
        indent=2,
    )

# Save 2 unseen test samples (1 Healthy, 1 Parkinson's) for Frontend Demo buttons
healthy_idx = y_test[y_test == 0].index[0]
parkinsons_idx = y_test[y_test == 1].index[0]
sample_patients = {
    "healthy_sample": {
        "label": "Healthy (Actual Status: 0)",
        "features": {col: float(X_test.loc[healthy_idx, col]) for col in feature_names},
    },
    "parkinsons_sample": {
        "label": "Parkinson's (Actual Status: 1)",
        "features": {col: float(X_test.loc[parkinsons_idx, col]) for col in feature_names},
    },
}
with open(os.path.join(ARTIFACTS_DIR, "sample_patients.json"), "w") as f:
    json.dump(sample_patients, f, indent=2)

# 8. Generate Charts for Report & PPT
# Chart 1: Grouped Bar Chart (Accuracy, Precision, Recall, F1-Score)
plot_df = results_df.melt(
    id_vars="model",
    value_vars=["accuracy", "precision", "recall", "f1_score"],
    var_name="Metric",
    value_name="Score (%)",
)
plt.figure(figsize=(11, 6))
sns.barplot(data=plot_df, x="model", y="Score (%)", hue="Metric")
plt.title("Model Performance Comparison (Test Set)", fontsize=14, fontweight="bold")
plt.ylim(0, 108)
plt.xticks(rotation=15)
plt.legend(title="Metric", loc="lower right")
plt.tight_layout()
plt.savefig(os.path.join(CHARTS_DIR, "01_model_comparison_bar.png"), dpi=300)
plt.close()

# Chart 2: Confusion Matrices (2x3 Grid)
fig, axes = plt.subplots(2, 3, figsize=(13, 8))
for ax, (name, cm) in zip(axes.flat, conf_matrices.items()):
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Healthy (0)", "PD (1)"],
        yticklabels=["Healthy (0)", "PD (1)"],
        ax=ax,
    )
    ax.set_title(name, fontweight="bold")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
plt.suptitle("Confusion Matrices Across All Models", fontsize=15, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(CHARTS_DIR, "02_confusion_matrices.png"), dpi=300)
plt.close()

# Chart 3: ROC Curves
plt.figure(figsize=(9, 6))
for name, (fpr, tpr, auc) in roc_data.items():
    linestyle = "--" if "Baseline" in name else "-"
    plt.plot(fpr, tpr, linestyle=linestyle, linewidth=2, label=f"{name} (AUC = {auc:.3f})")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves Comparison", fontsize=14, fontweight="bold")
plt.legend(loc="lower right")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(CHARTS_DIR, "03_roc_curves.png"), dpi=300)
plt.close()

# Chart 4: Top 10 Feature Importances (from Random Forest)
rf_model = trained_models["Random Forest"]
importances = pd.Series(rf_model.feature_importances_, index=feature_names).sort_values(ascending=False).head(10)
plt.figure(figsize=(9, 6))
sns.barplot(x=importances.values, y=importances.index, color="#2563eb")
plt.title("Top 10 Most Important Biomedical Features (Random Forest)", fontsize=13, fontweight="bold")
plt.xlabel("Importance Score")
plt.ylabel("Voice Biomarker")
plt.tight_layout()
plt.savefig(os.path.join(CHARTS_DIR, "04_feature_importance.png"), dpi=300)
plt.close()

print(f"\nSaved model artifacts to: {ARTIFACTS_DIR}")
print(f"Saved 4 presentation charts to: {CHARTS_DIR}")
