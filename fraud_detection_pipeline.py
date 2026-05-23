import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_curve,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")


RANDOM_STATE = 42
DATA_PATH = "creditcard.csv"
TOP_K_FEATURES = 15


@dataclass
class EvaluationResult:
    name: str
    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float
    confusion: np.ndarray


def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """Apply lightweight preprocessing while keeping the original PCA-based feature set."""
    data = df.copy()
    data["Amount"] = np.log1p(data["Amount"])
    return data


def evaluate_model(
    name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
) -> EvaluationResult:
    return EvaluationResult(
        name=name,
        accuracy=accuracy_score(y_true, y_pred),
        precision=precision_score(y_true, y_pred, zero_division=0),
        recall=recall_score(y_true, y_pred, zero_division=0),
        f1=f1_score(y_true, y_pred, zero_division=0),
        roc_auc=roc_auc_score(y_true, y_prob),
        confusion=confusion_matrix(y_true, y_pred),
    )


def print_evaluation(result: EvaluationResult) -> None:
    print(f"\n{result.name}")
    print("-" * len(result.name))
    print(f"Accuracy : {result.accuracy:.4f}")
    print(f"Precision: {result.precision:.4f}")
    print(f"Recall   : {result.recall:.4f}")
    print(f"F1-Score : {result.f1:.4f}")
    print(f"ROC-AUC  : {result.roc_auc:.4f}")
    print("Confusion Matrix:")
    print(result.confusion)


def optimize_binary_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[float, float]:
    """Find threshold that maximizes F1-score on validation/test probabilities."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    f1_scores = (2 * precision[:-1] * recall[:-1]) / (precision[:-1] + recall[:-1] + 1e-12)
    best_index = int(np.argmax(f1_scores))
    return float(thresholds[best_index]), float(f1_scores[best_index])


def three_level_decision(probability: float) -> str:
    """Three-level risk decision using requested thresholds."""
    if probability < 0.30:
        return "Normal Transaction"
    if probability < 0.50:
        return "Warning / Suspicious Transaction"
    return "Fraud Transaction"


def main() -> None:
    print("Loading data...")
    df = pd.read_csv(DATA_PATH)
    df = preprocess_data(df)

    X = df.drop(columns=["Class"])
    y = df["Class"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    print("\nTraining baseline model (DummyClassifier, most_frequent)...")
    baseline = DummyClassifier(strategy="most_frequent")
    baseline.fit(X_train, y_train)
    baseline_pred = baseline.predict(X_test)
    baseline_prob = baseline.predict_proba(X_test)[:, 1]

    baseline_result = evaluate_model("Baseline Model", y_test, baseline_pred, baseline_prob)
    print_evaluation(baseline_result)

    print("\nApplying SMOTE on training data...")
    smote = SMOTE(random_state=RANDOM_STATE)
    X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)

    print("Selecting important features using SelectKBest (mutual_info_classif)...")
    selector = SelectKBest(score_func=mutual_info_classif, k=TOP_K_FEATURES)
    X_train_selected = selector.fit_transform(X_train_smote, y_train_smote)
    X_test_selected = selector.transform(X_test)

    selected_feature_names = X.columns[selector.get_support()].tolist()
    print(f"Selected {len(selected_feature_names)} features:")
    print(selected_feature_names)

    print("\nRunning RandomizedSearchCV for Random Forest hyperparameter tuning...")
    rf = RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1)
    param_distributions = {
        "n_estimators": [100, 200, 300, 500],
        "max_depth": [None, 8, 12, 16, 20],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
    }

    tuner = RandomizedSearchCV(
        estimator=rf,
        param_distributions=param_distributions,
        n_iter=20,
        scoring="f1",
        cv=3,
        verbose=1,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    tuner.fit(X_train_selected, y_train_smote)

    best_rf = tuner.best_estimator_
    print("Best parameters:")
    print(tuner.best_params_)

    print("\nRunning RandomizedSearchCV for Logistic Regression hyperparameter tuning...")
    lr = LogisticRegression(random_state=RANDOM_STATE, solver="liblinear", max_iter=2000)
    lr_param_distributions = {
        "C": np.logspace(-3, 2, 20),
        "penalty": ["l1", "l2"],
    }

    lr_tuner = RandomizedSearchCV(
        estimator=lr,
        param_distributions=lr_param_distributions,
        n_iter=20,
        scoring="f1",
        cv=3,
        verbose=1,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    lr_tuner.fit(X_train_selected, y_train_smote)
    best_lr = lr_tuner.best_estimator_
    print("Best parameters:")
    print(lr_tuner.best_params_)

    print("\nRunning RandomizedSearchCV for Decision Tree hyperparameter tuning...")
    dt = DecisionTreeClassifier(random_state=RANDOM_STATE)
    dt_param_distributions = {
        "max_depth": [None, 5, 8, 12, 16, 20],
        "min_samples_split": [2, 5, 10, 20],
        "min_samples_leaf": [1, 2, 4, 8],
        "criterion": ["gini", "entropy"],
    }

    dt_tuner = RandomizedSearchCV(
        estimator=dt,
        param_distributions=dt_param_distributions,
        n_iter=20,
        scoring="f1",
        cv=3,
        verbose=1,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    dt_tuner.fit(X_train_selected, y_train_smote)
    best_dt = dt_tuner.best_estimator_
    print("Best parameters:")
    print(dt_tuner.best_params_)

    models = {
        "Random Forest": best_rf,
        "Logistic Regression": best_lr,
        "Decision Tree": best_dt,
    }

    results_050 = []
    results_opt = []

    for model_name, model in models.items():
        y_prob = model.predict_proba(X_test_selected)[:, 1]

        optimized_threshold, best_f1_at_threshold = optimize_binary_threshold(y_test, y_prob)
        print(f"\n{model_name} optimized binary threshold (max F1): {optimized_threshold:.4f}")
        print(f"{model_name} best F1 at optimized threshold: {best_f1_at_threshold:.4f}")

        y_pred_050 = (y_prob >= 0.50).astype(int)
        y_pred_optimized = (y_prob >= optimized_threshold).astype(int)

        result_050 = evaluate_model(f"{model_name} (threshold=0.50)", y_test, y_pred_050, y_prob)
        result_opt = evaluate_model(
            f"{model_name} (threshold=optimized)",
            y_test,
            y_pred_optimized,
            y_prob,
        )

        print_evaluation(result_050)
        print_evaluation(result_opt)

        results_050.append(
            {
                "Model": model_name,
                "Accuracy": result_050.accuracy,
                "Precision": result_050.precision,
                "Recall": result_050.recall,
                "F1-Score": result_050.f1,
                "ROC-AUC": result_050.roc_auc,
            }
        )
        results_opt.append(
            {
                "Model": model_name,
                "Optimized Threshold": optimized_threshold,
                "Accuracy": result_opt.accuracy,
                "Precision": result_opt.precision,
                "Recall": result_opt.recall,
                "F1-Score": result_opt.f1,
                "ROC-AUC": result_opt.roc_auc,
            }
        )

    results_050_df = pd.DataFrame(results_050).round(4)
    results_opt_df = pd.DataFrame(results_opt).round(4)
    print("\n=== Model Comparison (threshold = 0.50) ===")
    print(results_050_df)
    print("\n=== Model Comparison (optimized threshold) ===")
    print(results_opt_df)

    # Requested 3-level decision logic for operational use (shown on best optimized-F1 model).
    best_model_name = results_opt_df.sort_values("F1-Score", ascending=False).iloc[0]["Model"]
    best_model = models[best_model_name]
    best_prob = best_model.predict_proba(X_test_selected)[:, 1]
    risk_labels = np.array([three_level_decision(p) for p in best_prob])
    risk_summary = pd.Series(risk_labels).value_counts().reindex(
        [
            "Normal Transaction",
            "Warning / Suspicious Transaction",
            "Fraud Transaction",
        ],
        fill_value=0,
    )

    print(f"\nThree-level decision summary for best model ({best_model_name}) (0.30 / 0.50 thresholds):")
    print(risk_summary)

    sample_output = pd.DataFrame(
        {
            "fraud_probability": best_prob[:10],
            "three_level_decision": risk_labels[:10],
            "actual_class": y_test[:10],
        }
    )
    print("\nSample probability-based decisions (first 10 rows):")
    print(sample_output)


if __name__ == "__main__":
    main()
