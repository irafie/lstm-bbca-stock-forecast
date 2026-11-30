# BBCA.JK Stock Price Forecasting using LSTM

**Name:** Rafie Susilo | **NIM:** 2802543605 | **Course:** Deep Learning

Colab notebook: https://colab.research.google.com/drive/1mJOht-SHEUcMFeG-cwwRccAbn8-SPC8I?usp=sharing

## 1. Introduction
Stock prices are sequential data: the price today depends on the trend of the days before it. This project builds an LSTM that predicts the next-day closing price of Bank Central Asia (BBCA.JK) from the previous 60 trading days. I chose LSTM over a plain RNN because its cell state and gates help it keep information over longer windows and reduce the vanishing gradient problem.

## 2. Case Description
Investors want a rough idea of where the price may go tomorrow. The task here is single-step regression: given the closing prices of the last 60 trading days, predict the closing price of the next day. Results are compared with a naive baseline that simply predicts "tomorrow's price = today's price", which is a hard baseline to beat for stock data. This is an educational experiment, not financial advice.

## 3. Data Description
- **Source:** Yahoo Finance via the `yfinance` library (https://finance.yahoo.com/quote/BBCA.JK)
- **Content:** daily historical data of BBCA.JK on the Indonesia Stock Exchange, from 2015-01-01 until the download date. A copy is saved as `BBCA_JK.csv`.
- **Rows:** 2,930 trading days (2015-01-02 to 2026-11-30)
- **Feature / target:** only the `Close` price (adjusted).
- **Split:** the first 80% of the dates for training and the last 20% for testing (586 trading days, 2024-06-25 to 2026-11-30), in time order so there is no look-ahead leakage. 20% of the training part is used for validation.
- **Preprocessing:** MinMax scaling (fitted on the training data only), then sliding windows of 60 days as input and the next day as the target.

## 4. Performance Analysis
**Model:** LSTM(64, return sequences) -> Dropout(0.2) -> LSTM(32) -> Dropout(0.2) -> Dense(1). Adam optimizer, MSE loss, batch size 32, up to 50 epochs with early stopping (patience 8).

| Model | RMSE (IDR) | MAE (IDR) | MAPE |
|---|---|---|---|
| LSTM | 275.81 | 217.89 | 3.08% |
| Naive baseline | 142.01 | 104.65 | 1.44% |

![Prediction](image.BBCA.png)

**Analysis**
- The LSTM follows the overall trend of the test period well, including the long decline from roughly 9,900 to 4,800 IDR.
- The prediction line is smoother than the actual price and tends to lag a few days behind sharp moves. It reacts after a spike or a drop, it does not anticipate it. This is typical for models that only see past prices.
- The LSTM did not beat the naive baseline: its RMSE of 275.81 IDR is almost double the baseline's 142.01 IDR, and the same gap shows in MAE (217.89 vs 104.65) and MAPE (3.08% vs 1.44%). Because the daily price changes little from one day to the next, copying today's price is already a strong prediction, and the LSTM's smoothing and lag add extra error on top of it.
- Stock prices are close to a random walk, and the model only uses the closing price. Adding volume, moving averages, or RSI, tuning the window size, or trying GRU / bidirectional LSTM could improve the result.

## 5. Coding
| File | Description |
|---|---|
| `Tugas2_LSTM_BBCA_Rafie_Susilo (1).ipynb` | Colab notebook with all outputs |
| `main.py` | Same pipeline as a script: data, preprocessing, model, evaluation, plots |
| `BBCA_JK.csv` | Data used in the experiment |
| `requirements.txt` | Python dependencies |
| `image.BBCA.png` | Actual vs predicted plot |

Run locally:
```bash
pip install -r requirements.txt
python main.py
```
