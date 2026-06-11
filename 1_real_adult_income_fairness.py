from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_openml
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


RESULTS = Path("results")
SEED = 42


def load_adult() -> pd.DataFrame:
    adult = fetch_openml("adult", version=2, as_frame=True)
    df = adult.frame.copy()
    df = df.replace("?", np.nan).dropna().reset_index(drop=True)
    target_col = "class"
    df[target_col] = df[target_col].astype(str).str.strip()
    df["income_gt_50k"] = df[target_col].isin([">50K", ">50K."]).astype(int)
    return df.drop(columns=[target_col])


def build_preprocessor(x: pd.DataFrame):
    categorical = x.select_dtypes(include=["category", "object"]).columns.tolist()
    numeric = [col for col in x.columns if col not in categorical]
    return ColumnTransformer(
        [
            ("num", StandardScaler(), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=10), categorical),
        ]
    )


def evaluate_models(x_train, x_test, y_train, y_test):
    pre = build_preprocessor(x_train)
    models = {
        "logistic_regression": Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=1200, class_weight="balanced"))]),
        "random_forest": Pipeline(
            [
                ("pre", build_preprocessor(x_train)),
                ("clf", RandomForestClassifier(n_estimators=250, max_depth=14, min_samples_leaf=4, random_state=SEED, n_jobs=-1, class_weight="balanced")),
            ]
        ),
    }
    rows = []
    fitted = {}
    for name, model in models.items():
        model.fit(x_train, y_train)
        pred = model.predict(x_test)
        proba = model.predict_proba(x_test)[:, 1]
        rows.append(
            {
                "model": name,
                "accuracy": round(accuracy_score(y_test, pred), 4),
                "f1": round(f1_score(y_test, pred), 4),
                "roc_auc": round(roc_auc_score(y_test, proba), 4),
            }
        )
        fitted[name] = model
    return pd.DataFrame(rows), fitted


def fairness_by_group(model, x_test: pd.DataFrame, y_test: pd.Series, group_col: str) -> pd.DataFrame:
    pred = model.predict(x_test)
    rows = []
    frame = x_test.copy()
    frame["y_true"] = y_test.values
    frame["y_pred"] = pred
    for group, gdf in frame.groupby(group_col, observed=False):
        if len(gdf) < 50:
            continue
        positives = gdf["y_true"] == 1
        negatives = gdf["y_true"] == 0
        tpr = ((gdf["y_pred"] == 1) & positives).sum() / max(positives.sum(), 1)
        fpr = ((gdf["y_pred"] == 1) & negatives).sum() / max(negatives.sum(), 1)
        rows.append(
            {
                "group_column": group_col,
                "group": str(group),
                "samples": len(gdf),
                "true_positive_rate": round(tpr, 4),
                "false_positive_rate": round(fpr, 4),
                "positive_prediction_rate": round((gdf["y_pred"] == 1).mean(), 4),
                "actual_positive_rate": round((gdf["y_true"] == 1).mean(), 4),
            }
        )
    return pd.DataFrame(rows).sort_values("samples", ascending=False)


def save_feature_importance(model, x_train: pd.DataFrame):
    pre = model.named_steps["pre"]
    clf = model.named_steps["clf"]
    names = pre.get_feature_names_out()
    if hasattr(clf, "feature_importances_"):
        values = clf.feature_importances_
    else:
        values = np.abs(clf.coef_[0])
    imp = pd.DataFrame({"feature": names, "importance": values}).sort_values("importance", ascending=False)
    imp.to_csv(RESULTS / "feature_importance.csv", index=False)
    top = imp.head(12).sort_values("importance")
    plt.figure(figsize=(8, 5))
    plt.barh(top["feature"], top["importance"], color="#4a8f5a")
    plt.title("Top Adult Income Features")
    plt.tight_layout()
    plt.savefig(RESULTS / "feature_importance.png", dpi=180)
    plt.close()


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    df = load_adult()
    df.to_csv(RESULTS / "adult_clean_sample.csv", index=False)
    x = df.drop(columns=["income_gt_50k"])
    y = df["income_gt_50k"]
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.25, stratify=y, random_state=SEED)

    metrics, fitted = evaluate_models(x_train, x_test, y_train, y_test)
    metrics.to_csv(RESULTS / "model_metrics.csv", index=False)
    pd.DataFrame(
        [
            {"metric": "rows_after_cleaning", "value": len(df)},
            {"metric": "train_rows", "value": len(x_train)},
            {"metric": "test_rows", "value": len(x_test)},
            {"metric": "positive_income_rate", "value": y.mean()},
        ]
    ).to_csv(RESULTS / "dataset_summary.csv", index=False)

    best_name = metrics.sort_values(["roc_auc", "f1"], ascending=False).iloc[0]["model"]
    best_model = fitted[best_name]
    fairness = pd.concat(
        [fairness_by_group(best_model, x_test, y_test, "sex"), fairness_by_group(best_model, x_test, y_test, "race")],
        ignore_index=True,
    )
    fairness.to_csv(RESULTS / "fairness_by_group.csv", index=False)
    save_feature_importance(best_model, x_train)

    plt.figure(figsize=(7, 4))
    plt.bar(metrics["model"], metrics["roc_auc"], color=["#3d6fb6", "#4a8f5a"])
    plt.ylim(0.75, 1.0)
    plt.ylabel("ROC-AUC")
    plt.title("Real Adult Income Model Comparison")
    plt.tight_layout()
    plt.savefig(RESULTS / "roc_auc_comparison.png", dpi=180)
    plt.close()

    sex_fairness = fairness[fairness["group_column"] == "sex"]
    plt.figure(figsize=(6, 4))
    plt.bar(sex_fairness["group"], sex_fairness["positive_prediction_rate"], color="#b26a3b")
    plt.ylabel("Positive prediction rate")
    plt.title(f"Selection Rate by Sex ({best_name})")
    plt.tight_layout()
    plt.savefig(RESULTS / "selection_rate_by_sex.png", dpi=180)
    plt.close()

    print(metrics.to_string(index=False))
    print(fairness.to_string(index=False))


if __name__ == "__main__":
    main()
