# Model Card: Crypto 15-Minute Direction Classifier

## Intended Use

This model estimates whether the next 15-minute candle will close higher than the current candle for selected Bybit crypto pairs.

## Not Intended For

This model is not intended for:

- financial advice
- live trading without further validation
- automated trading
- use without transaction cost and slippage analysis

## Data

The project uses historical 15-minute OHLCV data for:

- BTCUSDT
- ETHUSDT
- SOLUSDT
- XRPUSDT
- DOGEUSDT

## Target

The binary target is:

- `1` if `close(t+1) > close(t)`
- `0` otherwise

## Evaluation Design

Models are selected using validation ROC-AUC only.

The test set is used once after model family, hyperparameters, and threshold are frozen.

## Metrics

Primary metric:

- ROC-AUC

Secondary metrics:

- balanced accuracy
- accuracy
- F1 score

## Limitations

Short-horizon crypto direction prediction is extremely noisy.

The model uses OHLCV-derived features only. It does not use:

- order book data
- funding rates
- liquidation data
- news
- macroeconomic variables
- sentiment data
- transaction cost modelling
- slippage modelling

## Practical Risk

The model’s predictive performance is weak. It should not be treated as a profitable trading system.