"""LSTM next-day close price forecasting for BBCA.JK.
Run: python main.py
Outputs: BBCA_JK.csv, prediction.png, loss.png
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yfinance as yf
import tensorflow as tf
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

tf.keras.utils.set_random_seed(42)
TICKER, WINDOW = "BBCA.JK", 60

# 1. Data
df = yf.download(TICKER, start="2015-01-01", auto_adjust=True, progress=False)
if isinstance(df.columns, pd.MultiIndex):
    df.columns = df.columns.get_level_values(0)
df = df[["Close"]].dropna()
df.to_csv("BBCA_JK.csv")
prices = df.values
split = int(len(prices) * 0.8)

# 2. Preprocessing (scaler fitted on train only)
scaler = MinMaxScaler()
train_scaled = scaler.fit_transform(prices[:split])
test_scaled = scaler.transform(prices[split - WINDOW:])

def make_windows(arr, w):
    X = np.array([arr[i - w:i, 0] for i in range(w, len(arr))])[..., None]
    y = np.array([arr[i, 0] for i in range(w, len(arr))])
    return X, y

X_train, y_train = make_windows(train_scaled, WINDOW)
X_test, y_test = make_windows(test_scaled, WINDOW)

# 3. Model
model = Sequential([
    Input(shape=(WINDOW, 1)),
    LSTM(64, return_sequences=True), Dropout(0.2),
    LSTM(32), Dropout(0.2),
    Dense(1),
])
model.compile(optimizer="adam", loss="mse")
history = model.fit(X_train, y_train, epochs=50, batch_size=32, validation_split=0.2,
                    callbacks=[EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True)],
                    verbose=2)

# 4. Evaluation
pred = scaler.inverse_transform(model.predict(X_test, verbose=0)).ravel()
actual = scaler.inverse_transform(y_test.reshape(-1, 1)).ravel()
naive = scaler.inverse_transform(X_test[:, -1, :]).ravel()

def report(name, a, p):
    rmse = np.sqrt(mean_squared_error(a, p)); mae = mean_absolute_error(a, p)
    mape = np.mean(np.abs((a - p) / a)) * 100
    print(f"{name:<15} RMSE {rmse:8.2f} | MAE {mae:8.2f} | MAPE {mape:5.2f}%")

report("LSTM", actual, pred)
report("Naive baseline", actual, naive)

# 5. Plots
plt.figure(figsize=(12, 5))
plt.plot(df.index[split:], actual, label="Actual")
plt.plot(df.index[split:], pred, label="LSTM prediction")
plt.title("BBCA.JK - Actual vs Predicted Close Price (Test Set)")
plt.xlabel("Date"); plt.ylabel("Price (IDR)"); plt.legend(); plt.grid(alpha=0.3)
plt.savefig("prediction.png", dpi=150, bbox_inches="tight"); plt.close()

plt.figure(figsize=(7, 4))
plt.plot(history.history["loss"], label="Training loss")
plt.plot(history.history["val_loss"], label="Validation loss")
plt.xlabel("Epoch"); plt.ylabel("MSE"); plt.legend(); plt.grid(alpha=0.3)
plt.savefig("loss.png", dpi=150, bbox_inches="tight"); plt.close()
