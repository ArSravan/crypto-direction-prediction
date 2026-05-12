from pathlib import Path
import pandas as pd


EXPECTED_COLUMNS = {
    "datetime", "open", "high", "low", "close", "volume", "turnover"
}


def load_bybit_csv(path: str | Path, symbol: str) -> pd.DataFrame:
    path = Path(path)
    df = pd.read_csv(path)

    df.columns = [c.strip().lower() for c in df.columns]

    missing = EXPECTED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"{path.name} is missing columns: {missing}")

    df["datetime"] = pd.to_datetime(df["datetime"], utc=True, errors="coerce")

    numeric_cols = ["open", "high", "low", "close", "volume", "turnover"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["symbol"] = symbol
    return df


def merge_symbol_files(file_map: dict[str, str | Path]) -> pd.DataFrame:
    frames = []

    for symbol, path in file_map.items():
        frames.append(load_bybit_csv(path, symbol))

    data = pd.concat(frames, ignore_index=True)
    data = data.sort_values(["symbol", "datetime"]).reset_index(drop=True)
    data = data.drop_duplicates(subset=["symbol", "datetime"], keep="last")

    return data