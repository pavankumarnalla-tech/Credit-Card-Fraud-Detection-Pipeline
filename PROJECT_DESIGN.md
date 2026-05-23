# Credit Card Fraud Detection Using SMOTE, Feature Selection, Hyperparameter Tuning, and Threshold Optimization

This project is a compact academic fraud-detection pipeline built around the local `creditcard.csv` dataset. It has two entry points:

- `fraud_detection_pipeline.py` for the script version
- `Final_Fraud_Detection_Pipeline.ipynb` for the notebook version with EDA and plots

## 1) Dataset and Preprocessing
- Dataset: European cardholder fraud dataset (`creditcard.csv`)
- Input features: `Time`, `Amount`, `V1` to `V28`
- Target: `Class` where `0 = normal` and `1 = fraud`
- Preprocessing: `Amount` is transformed with `log1p` to reduce skewness

Why this matters:
- Fraud data is highly imbalanced.
- `Amount` is strongly right-skewed.
- A light preprocessing step keeps the pipeline simple and reproducible.

## 2) Baseline and Final Pipeline
Baseline model:
- `DummyClassifier(strategy="most_frequent")`
- Used only as a reference point

Final pipeline:
- Stratified train/test split
- SMOTE on the training split only
- `SelectKBest` feature selection
- Three tuned models: Random Forest, Logistic Regression, Decision Tree
- Binary threshold optimization using the precision-recall curve
- Three-level risk output for practical review workflows

## 3) Feature Selection
Method used:
- `SelectKBest(score_func=mutual_info_classif, k=15)`

Why it is included:
- removes weaker or redundant features,
- reduces overfitting risk,
- makes model comparison easier,
- helps keep tuning practical in a small project.

## 4) Hyperparameter Tuning
Method used:
- `RandomizedSearchCV` with F1 scoring

Models tuned:
- Random Forest
- Logistic Regression
- Decision Tree

Representative parameters explored:
- `n_estimators`
- `max_depth`
- `min_samples_split`
- `min_samples_leaf`
- `C` for Logistic Regression
- `penalty` for Logistic Regression
- `criterion` for Decision Tree

Why tuning helps:
- improves minority-class detection,
- gives a fair comparison across models,
- makes the final choice evidence-based instead of intuitive.

## 5) Threshold Optimization and Risk Policy
Binary threshold optimization:
- predicted probabilities are evaluated with the precision-recall curve,
- the threshold that maximizes F1 is selected.

Three-level decision policy:
- `p < 0.30` -> Normal Transaction
- `0.30 <= p < 0.50` -> Warning / Suspicious Transaction
- `p >= 0.50` -> Fraud Transaction

Why this is useful:
- standard binary classification forces a single hard cutoff,
- the middle band gives analysts a review queue,
- it is closer to how fraud monitoring is used in practice.

## 6) Evaluation Metrics
The pipeline reports:
- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC
- Confusion Matrix

Reporting is done for:
- the baseline model,
- all three tuned models,
- threshold `0.50`,
- optimized threshold.

## 7) Notebook Runtime Note
The notebook is intentionally configured for interactive use, so faster settings are preferred when running it end-to-end:

- use SMOTE on the training set only,
- cap the tuning subset when needed,
- reduce CV folds and search iterations for quick experiments.

This keeps the notebook usable on a normal laptop without changing the core methodology.

## 8) Run
Script:
```bash
python fraud_detection_pipeline.py
```

Notebook:
```bash
jupyter notebook Final_Fraud_Detection_Pipeline.ipynb
```

This project is offline-only and suitable for a second-year mini project or journal-style write-up.
