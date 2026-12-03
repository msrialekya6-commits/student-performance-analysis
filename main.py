"""
Student Performance Analysis and Prediction
-------------------------------------------
Pipeline: load -> clean -> explore -> model -> evaluate -> save.

Dataset: UCI "Student Performance" (student-mat.csv, separator ';')
Put it in data/student-mat.csv. If the file is missing, a synthetic
dataset with the same column names is generated so the code still runs.

Run:  python main.py
"""

from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")  # save charts without opening windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

# ----------------------------------------------------------------- config
BASE = Path(__file__).parent
DATA_PATH = BASE / "data" / "student-mat.csv"
IMG_DIR = BASE / "images"
MODEL_DIR = BASE / "models"
RESULT_DIR = BASE / "results"
TARGET = "G3"          # final grade (0-20)
RANDOM_STATE = 42

sns.set_theme(style="whitegrid")


# ------------------------------------------------------------ 1. load data
def make_synthetic_data(n: int = 500) -> pd.DataFrame:
    """Create fake data with realistic relationships (for demo only)."""
    rng = np.random.default_rng(RANDOM_STATE)
    df = pd.DataFrame({
        "sex": rng.choice(["F", "M"], n),
        "age": rng.integers(15, 22, n),
        "studytime": rng.integers(1, 5, n),
        "failures": rng.choice([0, 1, 2, 3], n, p=[0.8, 0.1, 0.06, 0.04]),
        "absences": rng.poisson(5, n),
        "freetime": rng.integers(1, 6, n),
        "goout": rng.integers(1, 6, n),
        "health": rng.integers(1, 6, n),
        "internet": rng.choice(["yes", "no"], n, p=[0.85, 0.15]),
    })
    df["G1"] = np.clip(8 + 1.2 * df.studytime - 2 * df.failures
                       + rng.normal(0, 2.5, n), 0, 20).round()
    df["G2"] = np.clip(df.G1 + rng.normal(0.3, 1.5, n), 0, 20).round()
    df["G3"] = np.clip(df.G2 + 0.2 * df.studytime - 0.05 * df.absences
                       + rng.normal(0, 1.2, n), 0, 20).round()
    # add a few missing values so the cleaning step has work to do
    df.loc[rng.choice(n, 10, replace=False), "absences"] = np.nan
    return df


def load_data() -> pd.DataFrame:
    if DATA_PATH.exists():
        print(f"Loading dataset from {DATA_PATH}")
        return pd.read_csv(DATA_PATH, sep=";")
    print("student-mat.csv not found -> using synthetic data (demo mode)")
    return make_synthetic_data()


# ----------------------------------------------------------- 2. clean data
def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    print("\n--- Raw data overview ---")
    print("Shape:", df.shape)
    print("Missing values:\n", df.isna().sum()[df.isna().sum() > 0])
    print("Duplicate rows:", df.duplicated().sum())

    df = df.drop_duplicates().copy()

    # fill numeric gaps with median, categorical gaps with mode
    for col in df.columns:
        if df[col].isna().any():
            if pd.api.types.is_numeric_dtype(df[col]):
                df[col] = df[col].fillna(df[col].median())
            else:
                df[col] = df[col].fillna(df[col].mode()[0])

    # remove extreme outliers in absences (IQR rule)
    if "absences" in df.columns:
        q1, q3 = df["absences"].quantile([0.25, 0.75])
        upper = q3 + 3 * (q3 - q1)
        before = len(df)
        df = df[df["absences"] <= upper]
        print(f"Removed {before - len(df)} extreme absence outliers")

    return df.reset_index(drop=True)


# ----------------------------------------------------------------- 3. EDA
def run_eda(df: pd.DataFrame) -> None:
    IMG_DIR.mkdir(exist_ok=True)
    print("\n--- Summary statistics ---")
    print(df.describe().T.round(2))

    # distribution of final grade
    plt.figure(figsize=(7, 4))
    sns.histplot(df[TARGET], bins=20, kde=True)
    plt.title("Distribution of Final Grade (G3)")
    plt.tight_layout()
    plt.savefig(IMG_DIR / "01_grade_distribution.png", dpi=150)
    plt.close()

    # correlation heatmap
    plt.figure(figsize=(9, 7))
    corr = df.corr(numeric_only=True)
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0)
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(IMG_DIR / "02_correlation_heatmap.png", dpi=150)
    plt.close()

    # study time vs final grade
    plt.figure(figsize=(7, 4))
    sns.boxplot(x="studytime", y=TARGET, data=df)
    plt.title("Study Time vs Final Grade")
    plt.tight_layout()
    plt.savefig(IMG_DIR / "03_studytime_vs_grade.png", dpi=150)
    plt.close()

    # absences vs final grade
    plt.figure(figsize=(7, 4))
    sns.regplot(x="absences", y=TARGET, data=df,
                scatter_kws={"alpha": 0.4}, line_kws={"color": "red"})
    plt.title("Absences vs Final Grade")
    plt.tight_layout()
    plt.savefig(IMG_DIR / "04_absences_vs_grade.png", dpi=150)
    plt.close()

    # average grade by group (pandas groupby)
    for col in ["sex", "internet"]:
        if col in df.columns:
            print(f"\nAverage {TARGET} by {col}:")
            print(df.groupby(col)[TARGET].mean().round(2))

    top = corr[TARGET].drop(TARGET).abs().sort_values(ascending=False).head(3)
    print("\nTop 3 features correlated with", TARGET)
    print(top.round(3))


# ------------------------------------------------------ 4. prepare features
def prepare_features(df: pd.DataFrame):
    X = pd.get_dummies(df.drop(columns=[TARGET]), drop_first=True)
    y = df[TARGET]
    return train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE)


# ------------------------------------------------------------ 5. modelling
def evaluate(name, model, X_train, X_test, y_train, y_test) -> dict:
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    cv = cross_val_score(model, X_train, y_train, cv=5, scoring="r2")
    return {
        "model": name,
        "R2": r2_score(y_test, pred),
        "MAE": mean_absolute_error(y_test, pred),
        "RMSE": np.sqrt(mean_squared_error(y_test, pred)),
        "CV_R2_mean": cv.mean(),
    }


def train_and_compare(X_train, X_test, y_train, y_test):
    models = {
        "Linear Regression": Pipeline([("scale", StandardScaler()),
                                       ("model", LinearRegression())]),
        "Ridge": Pipeline([("scale", StandardScaler()),
                           ("model", Ridge(alpha=1.0))]),
        "Random Forest": RandomForestRegressor(
            n_estimators=200, random_state=RANDOM_STATE),
    }
    rows = [evaluate(n, m, X_train, X_test, y_train, y_test)
            for n, m in models.items()]
    results = pd.DataFrame(rows).sort_values("R2", ascending=False)
    print("\n--- Model comparison ---")
    print(results.round(3).to_string(index=False))

    RESULT_DIR.mkdir(exist_ok=True)
    results.round(4).to_csv(RESULT_DIR / "metrics.csv", index=False)

    best_name = results.iloc[0]["model"]
    print(f"\nBest model: {best_name}")
    return best_name, models[best_name]


# ------------------------------------------------------- 6. result visuals
def plot_predictions(model, X_test, y_test) -> None:
    pred = model.predict(X_test)
    plt.figure(figsize=(6, 6))
    plt.scatter(y_test, pred, alpha=0.5)
    lims = [0, 20]
    plt.plot(lims, lims, "r--", label="Perfect prediction")
    plt.xlabel("Actual G3")
    plt.ylabel("Predicted G3")
    plt.title("Actual vs Predicted Final Grade")
    plt.legend()
    plt.tight_layout()
    plt.savefig(IMG_DIR / "05_actual_vs_predicted.png", dpi=150)
    plt.close()


def plot_feature_importance(model, feature_names) -> None:
    if hasattr(model, "feature_importances_"):
        values = model.feature_importances_
    elif hasattr(model, "named_steps"):
        values = np.abs(model.named_steps["model"].coef_)
    else:
        return
    imp = (pd.Series(values, index=feature_names)
           .sort_values(ascending=False).head(10))
    plt.figure(figsize=(8, 5))
    sns.barplot(x=imp.values, y=imp.index, color="steelblue")
    plt.title("Top 10 Most Important Features")
    plt.tight_layout()
    plt.savefig(IMG_DIR / "06_feature_importance.png", dpi=150)
    plt.close()


# -------------------------------------------------------------------- main
def main() -> None:
    df = clean_data(load_data())
    run_eda(df)

    X_train, X_test, y_train, y_test = prepare_features(df)
    best_name, best_model = train_and_compare(X_train, X_test, y_train, y_test)

    plot_predictions(best_model, X_test, y_test)
    plot_feature_importance(best_model, X_train.columns)

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(best_model, MODEL_DIR / "best_model.joblib")
    print(f"\nSaved model to {MODEL_DIR / 'best_model.joblib'}")
    print(f"Charts saved in {IMG_DIR}")


if __name__ == "__main__":
    main()