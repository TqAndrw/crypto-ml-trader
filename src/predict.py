import numpy as np
import pandas as pd
from pathlib import Path
from xgboost import XGBClassifier

FEATURES = ["ret_1","logret_1","vol_24","rsi_14","macd","macd_sig","ema_gap","volume"]
LABEL_MAP = {-1: 0, 0: 1, 1: 2}            # used in training
INV_LABEL = {v: k for k, v in LABEL_MAP.items()}  # back to {-1,0,1}

def load_model_for(tf: str):
    json_path = f"models/xgb_{tf}.json"
    joblib_path = f"models/xgb_{tf}.joblib"
    model = XGBClassifier()
    try:
        model.load_model(json_path)
        return model
    except Exception:
        # fallback: joblib
        import joblib
        return joblib.load(joblib_path)

def predict_one(tf: str, in_path: str, out_csv: str):
    df = pd.read_parquet(in_path)

    # X (features) and targets
    X = df[FEATURES].replace([np.inf, -np.inf], np.nan).dropna()
    # Align y with X index; keep y in original {-1,0,1} form for 'y_true'
    y_true = df.loc[X.index, "y_cls"].astype(int)

    # 80/20 time split
    cut = int(len(X) * 0.80)
    Xte = X.iloc[cut:]
    yte = y_true.iloc[cut:]

    # load model
    model = load_model_for(tf)

    # predict probabilities & classes
    proba = model.predict_proba(Xte)             # shape: (n, 3)
    pred_idx = proba.argmax(axis=1)              # 0/1/2
    y_pred = np.vectorize(INV_LABEL.get)(pred_idx)  # back to -1/0/1

    # realized next-bar return we’re predicting (already in file)
    ret_fwd = df.loc[Xte.index, "y_reg"]

    # add convenience columns
    out = pd.DataFrame({
        "y_true": yte.values,            # -1 / 0 / 1
        "y_pred": y_pred,                # -1 / 0 / 1
        "p_down": proba[:, 0],
        "p_flat": proba[:, 1],
        "p_up":   proba[:, 2],
        "ret_fwd": ret_fwd.values,
        "close":   df.loc[Xte.index, "close"].values,
    }, index=Xte.index)

    Path("reports").mkdir(exist_ok=True)
    out.to_csv(out_csv)
    print(f"[{tf}] saved predictions -> {out_csv} (rows={len(out)})")

if __name__ == "__main__":
    predict_one("1h", "data/features/BTCUSDT_1h_labeled.parquet", "reports/preds_1h.csv")
    predict_one("1d", "data/features/BTCUSDT_1d_labeled.parquet", "reports/preds_1d.csv")
