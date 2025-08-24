import numpy as np
import pandas as pd
from pathlib import Path

def backtest(preds_csv: str, prob_th: float = 0.55, long_only: bool = True,
             taker_bps: float = 5.0, slippage_bps: float = 2.0) -> pd.DataFrame:
    """
    Turn class probabilities into positions, apply costs, compute equity.
    costs are per trade event (enter/exit/flip).
    """
    df = pd.read_csv(preds_csv, parse_dates=[0], index_col=0)

    # choose position based on probabilities
    if long_only:
        pos = np.where(df["p_up"].values >= prob_th, 1, 0)
    else:
        # long if up is confident, short if down is confident, else flat
        pos = np.where(df["p_up"].values >= prob_th, 1,
              np.where(df["p_down"].values >= prob_th, -1, 0))

    # trading costs in fraction terms (bps → % → fraction)
    trade_cost = (taker_bps + slippage_bps) / 10000.0

    # realized next-bar return we predicted
    r = df["ret_fwd"].values

    # when position changes, we pay costs
    turns = np.diff(np.r_[0, pos]) != 0
    gross = pos * r
    net = gross - turns.astype(float) * trade_cost

    # equity curve & drawdown
    eq = (1.0 + net).cumprod()
    dd = eq / np.maximum.accumulate(eq) - 1.0

    out = df.copy()
    out["pos"] = pos
    out["gross_ret"] = gross
    out["net_ret"] = net
    out["equity"] = eq
    out["drawdown"] = dd
    return out

def summarize(trades: pd.DataFrame, bars_per_year: int) -> dict:
    rets = trades["net_ret"].values
    n = len(rets)
    if n == 0:
        return {"CAGR": 0.0, "Vol": 0.0, "Sharpe": 0.0, "MaxDD": 0.0,
                "HitRatio": 0.0, "Turnover": 0.0, "Bars": 0}

    # annualization
    ann = (1.0 + rets).prod() ** (bars_per_year / n) - 1.0
    vol = rets.std() * np.sqrt(bars_per_year)
    sharpe = ann / vol if vol > 0 else 0.0
    mdd = trades["drawdown"].min()
    turns = (np.diff(np.r_[0, trades["pos"].values]) != 0).mean()
    hit = (trades.loc[turns, "net_ret"] > 0).mean() if isinstance(turns, pd.Series) else None

    return {"CAGR": ann, "Vol": vol, "Sharpe": sharpe, "MaxDD": mdd,
            "Turnover": float(turns), "Bars": int(n)}

def run_all(prob_th=0.55, long_only=True, taker_bps=5.0, slippage_bps=2.0):
    Path("reports").mkdir(exist_ok=True)
    rows = []

    # 1h
    bt_1h = backtest("reports/preds_1h.csv", prob_th, long_only, taker_bps, slippage_bps)
    bt_1h.to_csv("reports/trades_1h.csv")
    rows.append({"timeframe": "1h", **summarize(bt_1h, bars_per_year=24*365)})

    # 1d
    bt_1d = backtest("reports/preds_1d.csv", prob_th, long_only, taker_bps, slippage_bps)
    bt_1d.to_csv("reports/trades_1d.csv")
    rows.append({"timeframe": "1d", **summarize(bt_1d, bars_per_year=252)})

    pd.DataFrame(rows).to_csv("reports/metrics_summary.csv", index=False)
    print("Saved: reports/trades_1h.csv, reports/trades_1d.csv, reports/metrics_summary.csv")

if __name__ == "__main__":
    run_all(prob_th=0.55, long_only=True, taker_bps=5.0, slippage_bps=2.0)
