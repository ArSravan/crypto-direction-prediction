import pandas as pd
from src.splits import time_train_val_test_split


def test_time_split_order():
    dates = pd.date_range("2024-01-01", periods=500, freq="D", tz="UTC")

    df = pd.DataFrame({
        "datetime": dates,
        "symbol": "BTCUSDT",
        "target": 1,
    })

    train, validation, test = time_train_val_test_split(
        df,
        test_days=100,
        validation_days=50,
    )

    assert train["datetime"].max() < validation["datetime"].min()
    assert validation["datetime"].max() < test["datetime"].min()