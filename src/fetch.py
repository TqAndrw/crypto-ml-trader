#import modules
import time
import pandas as pd
import ccxt
from pathlib import Path

#function header
def fetch_ohlcv(exchange="binance", symbol="BTC/USDT", timeframe="1h",
                since="2021-01-01", until="2025-08-01", out_path="data/raw/BTCUSDT_1h.parquet"):
    ex = getattr(ccxt, exchange)({"enableRateLimit": True})

    #Convert dates to ms
    since_ms = int(pd.Timestamp(since, tz="UTC").timestamp() * 1000)
    until_ms = int(pd.Timestamp(until, tz="UTC").timestamp() * 1000)

    #fetch loop 
    all_rows = []
    ms_per_bar = ex.parse_timeframe(timeframe) * 1000

    while since_ms < until_ms:
        batch = ex.fetch_ohlcv(symbol, timeframe=timeframe, since=since_ms, limit=1000)
        if not batch:
            break
        all_rows += batch
        since_ms = batch[-1][0] + ms_per_bar
        time.sleep(ex.rateLimit / 1000)  # avoid bans

    #Build dataframe
    df = pd.DataFrame(all_rows, columns=["ts","open","high","low","close","volume"])
    df["ts"] = pd.to_datetime(df["ts"], unit="ms", utc=True)
    df = df.set_index("ts").sort_index()

    #Save to Parquet
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path)
    return df

if __name__ == "__main__":
    fetch_ohlcv(timeframe="1h", out_path="data/raw/BTCUSDT_1h.parquet")
    fetch_ohlcv(timeframe="1d", out_path="data/raw/BTCUSDT_1d.parquet")
