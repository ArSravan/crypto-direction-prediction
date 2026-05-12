import pandas as pd
from src.features import add_target


def test_target_uses_future_close():
    df = pd.DataFrame({
        "symbol": ["BTCUSDT", "BTCUSDT", "BTCUSDT"],
        "datetime": pd.to_datetime([
            "2024-01-01 00:00:00",
            "2024-01-01 00:15:00",
            "2024-01-01 00:30:00",
        ], utc=True),
        "open": [100, 101, 99],
        "high": [102, 102, 100],
        "low": [99, 98, 97],
        "close": [100, 101, 99],
        "volume": [10, 20, 30],
        "turnover": [1000, 2000, 3000],
    })

    result = add_target(df)

    assert result.loc[0, "target"] == 1
    assert result.loc[1, "target"] == 0
    assert pd.isna(result.loc[2, "target"])