import pandas as pd
import numpy as np

def make_labels(feat_path: str, out_path: str, horizon: int = 1, deadband_bps: int = 5):
    """
    horizon: how many bars ahead to predict
    deadband_bps: |return| < deadband -> 0 (flat)
    """
    df = pd.read_parquet(feat_path).copy()

    # realized forward return for the *next* bar(s)
    fwd_ret = df["close"].pct_change(horizon).shift(-horizon)
    df["y_reg"] = fwd_ret

    # 3-class target
    thresh = deadband_bps / 10000.0
    y_cls = np.where(fwd_ret >  thresh,  1,
             np.where(fwd_ret < -thresh, -1, 0))
    df["y_cls"] = y_cls

    # drop rows that don’t have a target yet (end of series)
    df = df.dropna(subset=["y_reg","y_cls"])

    df.to_parquet(out_path)
    return df

if __name__ == "__main__":
    make_labels("data/features/BTCUSDT_1h.parquet", "data/features/BTCUSDT_1h_labeled.parquet", horizon=1, deadband_bps=5)
    make_labels("data/features/BTCUSDT_1d.parquet", "data/features/BTCUSDT_1d_labeled.parquet", horizon=1, deadband_bps=5)
    print("Labeled files saved.")
