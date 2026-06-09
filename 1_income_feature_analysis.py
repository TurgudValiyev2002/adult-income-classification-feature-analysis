from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RESULTS = Path("results")
RNG = np.random.default_rng(42)

def make_data(n=1200):
    age = RNG.integers(18, 70, n)
    education_num = RNG.integers(6, 17, n)
    hours = RNG.integers(20, 65, n)
    capital_gain = RNG.choice([0, 0, 0, 1000, 3000, 8000], n)
    workclass = RNG.choice(["private", "self_employed", "government"], n, p=[0.72, 0.13, 0.15])
    score = 0.04 * age + 0.45 * education_num + 0.05 * hours + 0.00025 * capital_gain + (workclass == "self_employed") * 0.5 + RNG.normal(0, 2.0, n)
    income = (score > np.quantile(score, 0.68)).astype(int)
    return pd.DataFrame({"age": age, "education_num": education_num, "hours_per_week": hours, "capital_gain": capital_gain, "workclass": workclass, "income_gt_50k": income})

def main():
    RESULTS.mkdir(exist_ok=True)
    df = make_data()
    df.to_csv(RESULTS / "synthetic_adult_style_data.csv", index=False)
    x = df.drop(columns=["income_gt_50k"])
    y = df["income_gt_50k"]
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.25, stratify=y, random_state=42)
    num = ["age", "education_num", "hours_per_week", "capital_gain"]
    cat = ["workclass"]
    pre = ColumnTransformer([("num", StandardScaler(), num), ("cat", OneHotEncoder(handle_unknown="ignore"), cat)])
    models = {
        "logistic_regression": Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=1000))]),
        "random_forest": Pipeline([("pre", pre), ("clf", RandomForestClassifier(n_estimators=200, max_depth=5, random_state=42))]),
    }
    rows = []
    for name, model in models.items():
        model.fit(x_train, y_train)
        pred = model.predict(x_test)
        proba = model.predict_proba(x_test)[:, 1]
        rows.append({"model": name, "accuracy": round(accuracy_score(y_test, pred), 4), "f1": round(f1_score(y_test, pred), 4), "roc_auc": round(roc_auc_score(y_test, proba), 4)})
    metrics = pd.DataFrame(rows)
    metrics.to_csv(RESULTS / "model_metrics.csv", index=False)
    rf = models["random_forest"]
    names = rf.named_steps["pre"].get_feature_names_out()
    imp = pd.DataFrame({"feature": names, "importance": rf.named_steps["clf"].feature_importances_}).sort_values("importance", ascending=False)
    imp.to_csv(RESULTS / "feature_importance.csv", index=False)
    plt.figure(figsize=(7, 4))
    top = imp.head(8).sort_values("importance")
    plt.barh(top["feature"], top["importance"], color="#4a8f5a")
    plt.title("Top Income Classification Features")
    plt.tight_layout()
    plt.savefig(RESULTS / "feature_importance.png", dpi=160)
    print(metrics.to_string(index=False))

if __name__ == "__main__":
    main()
