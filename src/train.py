import numpy as np
import pandas as pd
from pathlib import Path
import yaml
from xgboost import XGBClassifier

CFG_PATH = "config.yaml"
CFG = yaml.safe_load(open(CFG_PATH, "r"))

LABEL_MAP = {-1: 0, 0: 1, 1: 2}   # XGBoost expects 0..K-1
FEATURES = ["ret_1","logret_1","vol_24","rsi_14","macd","macd_sig","ema_gap","volume"]

def train_one(tf: str):
    path = f"data/features/BTCUSDT_{tf}_labeled.parquet"
    df = pd.read_parquet(path)

    # X (features) and y (mapped labels)
    X = df[FEATURES].replace([np.inf, -np.inf], np.nan).dropna()
    y = df.loc[X.index, "y_cls"].map(LABEL_MAP).astype(int)

    # time-ordered 80/20 split
    cut = int(len(X) * 0.80)
    Xtr, ytr = X.iloc[:cut], y.iloc[:cut]

    # simple class weights (inverse frequency on train)
    freq = ytr.value_counts(normalize=True)
    w = ytr.map(lambda c: 1.0 / freq[c]).values

    # XGBoost params (use config if present; fall back to safe regularization)
    p = (CFG.get("model", {}).get("params", {}).get("xgboost", {})) or {}
    model = XGBClassifier(
        n_estimators=p.get("n_estimators", 600),
        max_depth=p.get("max_depth", 3),
        learning_rate=p.get("learning_rate", 0.03),
        subsample=p.get("subsample", 0.7),
        colsample_bytree=p.get("colsample_bytree", 0.7),
        min_child_weight=p.get("min_child_weight", 5),
        reg_lambda=p.get("reg_lambda", 1.0),
        n_jobs=4,
        eval_metric="mlogloss",
        random_state=42,
    )

    model.fit(Xtr, ytr, sample_weight=w)

    # save
    Path("models").mkdir(exist_ok=True)
    out = f"models/xgb_{tf}.json"
    try:
        model.save_model(out)
    except Exception:
        import joblib
        out = out.replace(".json", ".joblib")
        joblib.dump(model, out)

    print(f"[{tf}] trained on {len(Xtr)} rows; saved -> {out}")

if __name__ == "__main__":
    for tf in ["1h", "1d"]:
        train_one(tf)
