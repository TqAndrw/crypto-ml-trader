import pandas as pd, numpy as np
import ta
from pathlib import Path
def make_features(raw_path: str, out_path: str, kind: str):
    """
    kind: '1h' or '1d' (used if you want different window sizes later)
    """
    df = pd.read_parquet(raw_path).copy()
    # basic returns
    df["ret_1"]   = df["close"].pct_change()
    df["logret_1"]= np.log(df["close"]).diff()

    # hourly uses 24 bars ≈ 1 day; daily could use 20 bars ≈ month
    vol_win = 24 if kind=="1h" else 20
    df["vol_24"] = df["ret_1"].rolling(vol_win).std()

    # momentum / trend
    df["rsi_14"] = ta.momentum.RSIIndicator(df["close"], 14).rsi()
    macd = ta.trend.MACD(df["close"])
    df["macd"] = macd.macd()
    df["macd_sig"] = macd.macd_signal()

    ema_fast = ta.trend.EMAIndicator(df["close"], 10).ema_indicator()
    ema_slow = ta.trend.EMAIndicator(df["close"], 50).ema_indicator()
    df["ema_gap"] = ema_fast/ema_slow - 1
    
    #anti leakage: lag everything by 1
    feat_cols = ["ret_1","logret_1","vol_24","rsi_14","macd","macd_sig","ema_gap","volume"]
    df[feat_cols] = df[feat_cols].shift(1)
    
    #drop warmup NaNs and save
    df = df.dropna()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path)
    return df

if __name__ == "__main__":
    make_features("data/interim/BTCUSDT_1h_fixed.parquet", "data/features/BTCUSDT_1h.parquet", "1h")
    make_features("data/raw/BTCUSDT_1d.parquet",         "data/features/BTCUSDT_1d.parquet", "1d")

# after saving:
print("1h rows:", len(pd.read_parquet("data/features/BTCUSDT_1h.parquet")))
print("1d rows:", len(pd.read_parquet("data/features/BTCUSDT_1d.parquet")))
