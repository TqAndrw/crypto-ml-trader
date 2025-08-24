# Crypto Price Forecasting with Machine Learning

A quantitative trading research project using **machine learning** to forecast short-term cryptocurrency price movements (BTC/USDT) at hourly and daily horizons.  
The pipeline covers **data ingestion → feature engineering → labeling → walk-forward validation → trading strategy → backtest with costs → visualization**.

---

## 🚀 Project Overview
- Built an **end-to-end ML pipeline** for crypto forecasting.  
- Applied **XGBoost and Logistic Regression** to predict next-bar direction (-1 = down, 0 = flat, +1 = up).  
- Engineered features from returns, volatility, RSI, MACD, EMAs, and volume.  
- Generated **per-bar prediction vs actual** with probabilities.  
- Backtested strategy with **fees + slippage**, reporting Sharpe, CAGR, Max Drawdown.  
- Visualized equity curves and confusion matrices.  

---

## 📂 Repo Structure
crypto-ml-trader/
├─ src/ # source code
│ ├─ fetch.py # fetch OHLCV from Binance via CCXT
│ ├─ repair.py # repair gaps & zero volume
│ ├─ features.py # feature engineering with anti-leakage shift
│ ├─ labels.py # build classification/regression targets
│ ├─ validate.py # walk-forward CV baselines
│ ├─ train.py # fit model(s)
│ ├─ predict.py # hold-out predictions (per-bar)
│ ├─ backtest.py # trading backtest with costs
│ └─ plots.py # equity curves & confusion matrices
├─ data/ # raw + processed data (gitignored)
├─ models/ # trained models (gitignored)
├─ reports/ # predictions, trades, metrics, plots
├─ config.yaml # central config (symbols, fees, model params)
├─ requirements.txt # dependencies
└─ README.md


---

## 📊 Results

**Backtest summary (latest run):**

| Timeframe | CAGR   | Vol   | Sharpe | MaxDD | Turnover |
|-----------|--------|-------|--------|-------|----------|
| 1h        | -6.4%  | 6.3%  | -1.02  | -8.5% | 1.3%     |
| 1d        | 13.8%  | 27.3% | 0.50   | -20.7%| 34%      |

*(default: long-only, prob_th=0.55, costs = taker 5bps + slippage 2bps)*

### 📈 Equity Curves
<p align="center">
  <img src="reports/equity_1d.png" alt="Equity Curve 1d" width="48%">
  <img src="reports/equity_1h.png" alt="Equity Curve 1h" width="48%">
</p>

### 🔍 Confusion Matrices
<p align="center">
  <img src="reports/confmat_1d.png" alt="Confusion Matrix 1d" width="42%">
  <img src="reports/confmat_1h.png" alt="Confusion Matrix 1h" width="42%">
</p>

---

## 🛠️ Tech Stack
- **Python**: pandas, numpy, matplotlib  
- **ML**: scikit-learn, XGBoost  
- **Data**: CCXT (Binance OHLCV), Parquet storage  
- **Features**: technical indicators via `ta`  
- **Backtesting**: custom (probability threshold, fees, slippage)  

---

## 📌 Next Improvements
- Add **LSTM/Temporal CNN** models for sequence learning.  
- Enrich features with longer lags, cross-asset signals (ETH, SOL).  
- Add **probability calibration** (Platt scaling / isotonic).  
- Streamlit dashboard for interactive equity/metrics exploration.  

---

## ✨ CV / Portfolio Highlights
- Developed an **enterprise-style ML pipeline** for financial time series.  
- Engineered robust features & labels with **anti-leakage design**.  
- Implemented **walk-forward validation** to mimic live trading conditions.  
- Evaluated models with both **ML metrics** (accuracy, confusion matrix) and **finance metrics** (Sharpe, MaxDD, CAGR).  
- Produced a polished **GitHub-ready repo** with automated plots and results.

---

## ⚡ How to Run
```bash
# 1) clone repo
git clone https://github.com/<your-username>/crypto-ml-trader.git
cd crypto-ml-trader

# 2) install deps
python -m venv .venv
.\.venv\Scripts\activate   # (Windows)
pip install -r requirements.txt

# 3) fetch + preprocess
python src/fetch.py
python src/repair.py
python src/features.py
python src/labels.py

# 4) train + predict
python src/train.py
python src/predict.py

# 5) backtest + plots
python src/backtest.py
python src/plots.py

📬 Author

Tran Toan
📧 tqtoan5703@gmail.com
