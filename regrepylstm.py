# === Import Libraries ===
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from math import sqrt
from pandas.plotting import register_matplotlib_converters
register_matplotlib_converters()

# === Load and Prepare Dataset ===
data = pd.read_csv("Processed_S&P.csv")  # <-- Replace with your path
data['Date'] = pd.to_datetime(data['Date'])
data = data.sort_values('Date')
data.columns = data.columns.str.lower()
data_clean = data.dropna()

# === Feature Engineering ===
data_fe = data_clean.copy()
data_fe['close_lag1'] = data_fe['close'].shift(1)
data_fe['close_lag2'] = data_fe['close'].shift(2)
data_fe['return'] = (data_fe['close'] - data_fe['close_lag1']) / data_fe['close_lag1']
data_fe['ma10'] = data_fe['close'].rolling(window=10).mean()
data_fe['ma50'] = data_fe['close'].rolling(window=50).mean()
data_fe['volatility10'] = data_fe['return'].rolling(window=10).std()
data_fe.dropna(inplace=True)

# === Select and Scale Features for LSTM ===
lstm_features = ['close', 'return', 'ma10', 'ma50', 'volatility10']
scaler = StandardScaler()
scaled_data = scaler.fit_transform(data_fe[lstm_features])

# === Create LSTM Input Sequences ===
def create_lstm_dataset(data, look_back=10):
    X, y = [], []
    for i in range(len(data) - look_back):
        X.append(data[i:i + look_back])
        y.append(data[i + look_back, 0])  # close price is target
    return np.array(X), np.array(y)

# === Grid Search Function ===
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dropout, Dense

def lstm_grid_search(scaled_data, look_backs, units_list, dropouts, batch_sizes, epochs_list):
    results = []
    run = 1
    total_runs = len(look_backs) * len(units_list) * len(dropouts) * len(batch_sizes) * len(epochs_list)

    for look_back in look_backs:
        X_seq, y_seq = create_lstm_dataset(scaled_data, look_back)
        train_size = int(len(X_seq) * 0.8)
        X_train, X_test = X_seq[:train_size], X_seq[train_size:]
        y_train, y_test = y_seq[:train_size], y_seq[train_size:]

        for units in units_list:
            for dropout in dropouts:
                for batch_size in batch_sizes:
                    for epochs in epochs_list:
                        print(f"🔁 Run {run}/{total_runs}: LB={look_back}, Units={units}, Dropout={dropout}, Batch={batch_size}, Epochs={epochs}")
                        run += 1

                        model = Sequential()
                        model.add(LSTM(units=units, input_shape=(X_train.shape[1], X_train.shape[2])))
                        model.add(Dropout(dropout))
                        model.add(Dense(1))
                        model.compile(loss='mean_squared_error', optimizer='adam')

                        model.fit(X_train, y_train, epochs=epochs, batch_size=batch_size, verbose=0, validation_split=0.2)

                        y_pred = model.predict(X_test)
                        rmse = sqrt(mean_squared_error(y_test, y_pred))
                        mae = mean_absolute_error(y_test, y_pred)
                        r2 = r2_score(y_test, y_pred)

                        results.append({
                            'look_back': look_back,
                            'units': units,
                            'dropout': dropout,
                            'batch_size': batch_size,
                            'epochs': epochs,
                            'RMSE': rmse,
                            'MAE': mae,
                            'R2': r2
                        })

    return pd.DataFrame(results)

# === Define Hyperparameter Grid ===
look_backs = [10, 20]
units_list = [32, 64]
dropouts = [0.2, 0.3]
batch_sizes = [16, 32]
epochs_list = [50]

# === Run Grid Search ===
results_df = lstm_grid_search(
    scaled_data=scaled_data,
    look_backs=look_backs,
    units_list=units_list,
    dropouts=dropouts,
    batch_sizes=batch_sizes,
    epochs_list=epochs_list
)

# === Show Top 5 Configurations ===
top5 = results_df.sort_values(by='RMSE').reset_index(drop=True).head(5)
print("\n🔝 Top 5 LSTM Configurations:")
print(top5)
