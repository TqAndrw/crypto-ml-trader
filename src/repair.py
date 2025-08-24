import pandas as pd
from pathlib import Path

def repair_to_hourly(raw_path: str, out_path: str):
    df = pd.read_parquet(raw_path).sort_index()
    # 1) exact hourly index from first to last timestamp
    idx = pd.date_range(df.index.min(), df.index.max(), freq="1h", tz="UTC")
    df = df.reindex(idx)  # introduces NaNs for missing hours

    # 2) forward-fill CLOSE only to define flat synthetic bars
    # we do not forward-fill volume
    df["close"] = df["close"].ffill()

    # 3) build synthetic OHLC for rows that were missing
    # open/high/low become equal to the previous close for synthetic bars
    # for existing bars, keep original values
    missing = df["open"].isna()
    df.loc[missing, "open"] = df["close"]
    df.loc[missing, "high"] = df["close"]
    df.loc[missing, "low"]  = df["close"]
    df.loc[missing, "volume"] = 0.0

    # 4) fix weird volumes: clip negative to 0
    df["volume"] = df["volume"].clip(lower=0)

    # 5) sanity: prices must be positive & no NA
    for col in ["open","high","low","close","volume"]:
        if df[col].isna().any():
            raise ValueError(f"Column {col} still has NaNs after repair")
    if not (df["close"] > 0).all():
        raise ValueError("Close has non-positive values after repair")

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path)
    return df

if __name__ == "__main__":
    repair_to_hourly("data/raw/BTCUSDT_1h.parquet", "data/interim/BTCUSDT_1h_fixed.parquet")
    print("Saved repaired hourly -> data/interim/BTCUSDT_1h_fixed.parquet")
