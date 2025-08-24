import pandas as pd

def sanity(path):
    df = pd.read_parquet(path)
    print("\n---", path, "---")
    print("Rows:", len(df))
    print("From:", df.index.min(), "To:", df.index.max())
    print("Duplicate timestamps:", df.index.duplicated().sum())
    print("Close <= 0:", (df['close'] <= 0).sum())
    print("Volume <= 0:", (df['volume'] <= 0).sum())
    # look at gaps
    diffs = df.index.to_series().diff().value_counts().head()
    print("Most common time diffs:", diffs)

if __name__ == "__main__":
    sanity("data/raw/BTCUSDT_1h.parquet")
    sanity("data/raw/BTCUSDT_1d.parquet")
    # in src/checks.py, temporarily add:
    sanity("data/interim/BTCUSDT_1h_fixed.parquet")
