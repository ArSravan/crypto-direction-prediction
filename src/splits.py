import pandas as pd


def time_train_val_test_split(
    data: pd.DataFrame,
    test_days: int = 365,
    validation_days: int = 180,
):
    max_dt = data["datetime"].max()

    test_start = max_dt - pd.Timedelta(days=test_days)
    validation_start = test_start - pd.Timedelta(days=validation_days)

    train = data[data["datetime"] < validation_start].copy()
    validation = data[
        (data["datetime"] >= validation_start) & (data["datetime"] < test_start)
    ].copy()
    test = data[data["datetime"] >= test_start].copy()

    return train, validation, test