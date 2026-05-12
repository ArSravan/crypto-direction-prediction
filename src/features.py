import numpy as np
import pandas as pd


def add_target(data: pd.DataFrame, horizon: int = 1) -> pd.DataFrame:
    data = data.sort_values(["symbol", "datetime"]).copy()
    g = data.groupby("symbol", group_keys=False)

    future_close = g["close"].shift(-horizon)
    data["target"] = (future_close > data["close"]).astype("float")

    # last row per symbol has no future candle
    data.loc[future_close.isna(), "target"] = np.nan

    return data


def add_features(data: pd.DataFrame, lags: int = 32) -> pd.DataFrame:
    data = data.sort_values(["symbol", "datetime"]).copy()
    g = data.groupby("symbol", group_keys=False)

    data["ret_1"] = g["close"].pct_change(fill_method=None)
    data["logret_1"] = g["close"].transform(
        lambda s: np.log(s.replace(0, np.nan)).diff()
    )

    data["hl_spread"] = (data["high"] - data["low"]) / data["close"].replace(0, np.nan)
    data["oc_change"] = (data["close"] - data["open"]) / data["open"].replace(0, np.nan)

    data["vol_chg"] = g["volume"].transform(
        lambda s: s.replace(0, np.nan).pct_change(fill_method=None)
    )
    data["turn_chg"] = g["turnover"].transform(
        lambda s: s.replace(0, np.nan).pct_change(fill_method=None)
    )

    for window in [8, 16, 32, 96]:
        data[f"ret_vol_{window}"] = g["ret_1"].transform(
            lambda s: s.shift(1).rolling(window).std()
        )
        data[f"sma_ratio_{window}"] = g["close"].transform(
            lambda s: s.shift(1) / s.shift(1).rolling(window).mean()
        )

    for lag in range(1, lags + 1):
        data[f"ret_lag_{lag}"] = g["ret_1"].shift(lag)
        data[f"vol_chg_lag_{lag}"] = g["vol_chg"].shift(lag)

    return data


def prepare_model_data(data: pd.DataFrame, lags: int = 32) -> pd.DataFrame:
    data = add_target(data)
    data = add_features(data, lags=lags)

    data = data.replace([np.inf, -np.inf], np.nan)
    data = data.dropna().reset_index(drop=True)

    return data