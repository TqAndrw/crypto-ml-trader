import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score

def rolling_splits(idx, n_splits=5, min_train=2000, gap=24):
    n = len(idx)

    # Scale min_train to dataset size if it's too large
    # Aim for ~70% train, 30% for validation across folds
    if min_train >= n - 10:
        min_train = max(200, int(n * 0.6))   # 60% train as a fallback
        gap = max(1, int(0.01 * n))          # tiny gap but non-zero

    fold = max(1, (n - min_train) // n_splits)
    made_any = False
    for k in range(n_splits):
        tr_end = min_train + k * fold
        va_start = tr_end + gap
        va_end = va_start + fold
        if va_end >= n:
            break
        made_any = True
        yield (idx[:tr_end], idx[va_start:va_end])

    if not made_any:
        # last-resort: one split using 70/30 with a small gap
        tr_end = int(n * 0.7)
        va_start = tr_end + max(1, int(0.01 * n))
        va_end = n
        if va_start < va_end:
            yield (idx[:tr_end], idx[va_start:va_end])


def eval_file(path):
    df = pd.read_parquet(path)
    feats = [c for c in df.columns if c not in ["y_cls","y_reg"]]
    X = df[feats].replace([np.inf, -np.inf], float("nan")).dropna()
    # map labels to 0/1/2
    label_map = {-1: 0, 0: 1, 1: 2}
    y = df["y_cls"].loc[X.index].map(label_map).astype(int)
    idx = X.index.to_numpy()

    baselines = {
        "LogReg": Pipeline([("scaler", StandardScaler(with_mean=False)),
                            ("lr", LogisticRegression(max_iter=500))]),
        "XGB": XGBClassifier(n_estimators=400, max_depth=4, learning_rate=0.05,
                             subsample=0.8, colsample_bytree=0.8, n_jobs=4, eval_metric="mlogloss")
    }
    for name, model in baselines.items():
        scores = []
        for tr, va in rolling_splits(idx):
            Xtr, ytr = X.loc[tr], y.loc[tr]
            Xva, yva = X.loc[va], y.loc[va]
            model.fit(Xtr, ytr)
            pred = model.predict(Xva)
            scores.append(accuracy_score(yva, pred))
        print(path.split('/')[-1], name, "CV acc:", round(float(np.mean(scores)), 3))

if __name__ == "__main__":
    eval_file("data/features/BTCUSDT_1h_labeled.parquet")
    eval_file("data/features/BTCUSDT_1d_labeled.parquet")
