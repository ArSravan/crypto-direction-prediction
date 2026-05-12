# Crypto Direction Prediction — Bybit 15m (Multi-Asset)

This project builds a binary machine learning classifier that predicts whether the next 15-minute candle closes **up** or **down** using historical OHLCV data from multiple crypto symbols.

The workflow follows a Kaggle-style ML notebook structure:
- data validation
- exploratory analysis
- leakage-safe feature engineering
- time-based train/validation/test split
- multiple model comparison + improvement
- best model selection + final evaluation

---

## Dataset

- Source: https://www.kaggle.com/datasets/thisathdamiru/bybit-multi-crypto-historical-data-2020-2026?select=BYBIT_BTCUSDT_15m.csv
- Symbols used (5 datasets): `BTCUSDT`, `ETHUSDT`, `SOLUSDT`, `XRPUSDT`, `DOGEUSDT`
- Columns: `datetime, open, high, low, close, volume, turnover`
- Data is merged into a single dataset with an added `symbol` column.

---

## Objective (Target)

Binary target per symbol:

- `y = 1` if `close(t+1) > close(t)`
- `y = 0` otherwise

So the model predicts **next candle direction**.

---

## Key Evaluation Rule (Time Split)

To avoid look-ahead bias, the split is time-based (no shuffle):

- **Test set:** last **365 days** of available data  
- **Train set:** all earlier data  
- **Validation:** last 180 days inside the training window (used for model selection/tuning)

Primary metric: **ROC-AUC** (threshold-independent)  
Secondary metric: **Balanced Accuracy**

---

## Feature Engineering (Leakage-Safe)

Features are computed per symbol and use only information available up to time `t`:

- Rate-of-change: `ret_1`, `logret_1`, volume/turnover percentage changes  
- Candle shape: high-low spread, open-close change  
- Rolling indicators (shifted by 1 to prevent leakage):
  - rolling volatility
  - moving averages and SMA ratio
- Lag features for previous `T_LAGS = 32` steps:
  - lagged returns
  - lagged volume changes

Rows with NaNs from lag/rolling warm-up are dropped to form `data_model`.

---

## Models Compared (Baseline → Improved)

Models are compared using the validation set only. The test set is reserved for one final evaluation after model selection, hyperparameter tuning, and threshold tuning are complete.

- Logistic Regression (baseline)
- SGDClassifier (linear baseline alternative)
- RandomForest (nonlinear, interaction-friendly)
- HistGradientBoosting (strong nonlinear baseline)

### Validation Model Comparison

|        model          |   val_auc  | val_balanced_accuracy | val_accuracy |   val_f1  |
|-----------------------|------------|-----------------------|--------------|-----------|
|     RandomForest      |  0.542672	 |        0.530555	     |   0.530278   |  0.507177 |
| HistGradient Boosting |  0.542255  |        0.530338       |   0.530093   |  0.509875 |
| Logistic Regression   |  0.537208  |        0.526444       |   0.525752   |  0.460166 |
|   SGD Classifier      |  0.506166  |        0.505112       |   0.504444   |  0.438582 |

### Final Test Result

After selecting the final model using validation data only, the model was retrained on the full training window and evaluated once on the held-out test year.

|      model    | test_auc | test_balanced_accuracy | test_accuracy |  test_f1 |
|---------------|----------|------------------------|---------------|----------|
| Random Forest | 0.536627 |         0.525441       |    0.525405   | 0.530311 |			

## Key Figures

### Validation Model Comparison

![Validation ROC-AUC by Model](reports/figures/validation_auc_comparison.png)

### Final Test Confusion Matrix

![Final Test Confusion Matrix](reports/figures/confusion_matrix_final_test.png)

### Feature Importance

![Top 20 Feature Importances](reports/figures/feature_importance_top20.png)

### Final Model vs Naive Baselines

![Baseline Comparison](reports/figures/baseline_comparison.png)

---

## Project Files / Structure

```text
crypto-direction-prediction/
│
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── config.yaml
│
├── data/
│   ├── raw/              
│   ├── processed/        
│   └── README.md
│
├── notebooks/
│   ├── 01_data_merge_and_validation.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_model_training.ipynb
│   └── 04_final_evaluation.ipynb
│
├── src/
│   ├── __init__.py
│   ├── data.py
│   ├── features.py
│   ├── splits.py
│   ├── models.py
│   ├── evaluate.py
│   └── utils.py
│
├── reports/
│   ├── figures/
│   ├── metrics/
│   └── model_card.md
│
├── tests/
│   ├── test_features.py
│   ├── test_splits.py
│   └── test_no_leakage.py
│
└── .github/
    └── workflows/
        └── python-checks.yml
```

- `notebooks/01_data_merge_and_validation.ipynb` merges the 5 raw CSVs into the single merged file.
- `notebooks/03_model_training.ipynb` loads the merged file and trains/evaluates models.

---

## How to Run (VS Code)

### 1) Create environment (recommended)
Use Python 3.11 or 3.12 for best compatibility.

### 2) Install dependencies
```bash
pip install -r requirements.txt
```
