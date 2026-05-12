# Data Instructions

Raw and processed datasets are not included in this repository.

Download the Bybit multi-crypto historical dataset from Kaggle and place the raw CSV files in:

```text
data/raw/
```

Expected files:

```text
BYBIT_BTCUSDT_15m.csv
BYBIT_ETHUSDT_15m.csv
BYBIT_SOLUSDT_15m.csv
BYBIT_XRPUSDT_15m.csv
BYBIT_DOGEUSDT_15m.csv
```

The merge notebook creates the processed file:

```text
data/processed/bybit_15m_merged_clean.csv
```

Run the notebooks in this order:

```text
1. notebooks/01_data_merge_and_validation.ipynb
2. notebooks/02_eda.ipynb
3. notebooks/03_model_training.ipynb
4. notebooks/04_final_evaluation.ipynb
```