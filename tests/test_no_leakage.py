import pandas as pd
import pytest

from src.features import add_features


def test_lag_feature_uses_previous_return_not_current_return():
    df = pd.DataFrame({
        "symbol": ["BTCUSDT"] * 6,
        "datetime": pd.date_range(
            "2024-01-01",
            periods=6,
            freq="15min",
            tz="UTC",
        ),
        "open": [100, 100, 100, 100, 100, 100],
        "high": [101, 106, 104, 112, 109, 115],
        "low": [99, 99, 98, 100, 97, 101],
        "close": [100, 105, 102, 110, 108, 115],
        "volume": [100, 120, 90, 150, 130, 170],
        "turnover": [1000, 1250, 950, 1650, 1400, 1900],
    })

    result = add_features(df, lags=1)

    # ret_lag_1 at row 2 should equal ret_1 from row 1
    assert result.loc[2, "ret_lag_1"] == pytest.approx(result.loc[1, "ret_1"])

    # ret_lag_1 at row 2 should not equal current ret_1 from row 2
    assert result.loc[2, "ret_lag_1"] != pytest.approx(result.loc[2, "ret_1"])