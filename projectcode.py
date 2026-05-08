# === Import Libraries ===
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.dates import DateFormatter
from sklearn.preprocessing import StandardScaler
from pandas.plotting import register_matplotlib_converters
from scipy.stats import zscore

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from math import sqrt

register_matplotlib_converters()

# === Load and Prepare Dataset ===
data = pd.read_csv("C:/Users/umark/OneDrive/Desktop/Wayne State/Winter2025/CSC5800/Processed_S&P.csv")
data['Date'] = pd.to_datetime(data['Date'])
data = data.sort_values('Date')
data.columns = data.columns.str.lower()

# Check and clean missing values
missing_summary = data.isna().sum()
print("Missing value count:")
print(missing_summary[missing_summary > 0])
data_clean = data.dropna()

# # === PART 1: Visualizations without Feature Engineering ===
# # 1. Close Price Over Time
# plt.figure(figsize=(12, 6))
# plt.plot(data_clean['date'], data_clean['close'], color='steelblue')
# plt.title("S&P 500 Close Price Over Time")
# plt.xlabel("Date")
# plt.ylabel("Close Price")
# plt.grid(True)
# plt.show()

# # 2. Volume Over Time
# plt.figure(figsize=(12, 6))
# plt.plot(data_clean['date'], data_clean['volume'], color='darkgreen')
# plt.title("Trading Volume Over Time")
# plt.xlabel("Date")
# plt.ylabel("Volume")
# plt.grid(True)
# plt.show()

# # 3. EMA_10 vs EMA_50
# plt.figure(figsize=(12, 6))
# plt.plot(data_clean['date'], data_clean['close'], label='Close', color='black')
# plt.plot(data_clean['date'], data_clean['ema_10'], label='EMA 10', color='blue', linestyle='--')
# plt.plot(data_clean['date'], data_clean['ema_50'], label='EMA 50', color='red', linestyle=':')
# plt.title("Close Price with EMA10 and EMA50")
# plt.xlabel("Date")
# plt.ylabel("Price")
# plt.legend()
# plt.grid(True)
# plt.show()

# # 4. Momentum Indicators
# plt.figure(figsize=(12, 6))
# plt.plot(data_clean['date'], data_clean['mom'], label='mom', color='purple')
# plt.plot(data_clean['date'], data_clean['mom1'], label='mom1', color='darkorange', linestyle='--')
# plt.plot(data_clean['date'], data_clean['mom2'], label='mom2', color='forestgreen', linestyle=':')
# plt.title("Momentum Indicators")
# plt.xlabel("Date")
# plt.ylabel("Value")
# plt.legend()
# plt.grid(True)
# plt.show()

# # 5. Correlation Heatmap (Raw Features)
# tech_cols = data_clean.filter(regex='^(close|volume|ema|roc|mom)').copy()
# corr_matrix = tech_cols.corr()
# plt.figure(figsize=(10, 8))
# sns.heatmap(corr_matrix, annot=False, cmap='coolwarm', fmt=".2f", square=True)
# plt.title("Correlation of Technical Indicators")
# plt.show()

# === PART 2: Feature Engineering ===
data_fe = data_clean.copy()
data_fe['close_lag1'] = data_fe['close'].shift(1)
data_fe['close_lag2'] = data_fe['close'].shift(2)
data_fe['return'] = (data_fe['close'] - data_fe['close_lag1']) / data_fe['close_lag1']
data_fe['ma10'] = data_fe['close'].rolling(window=10).mean()
data_fe['ma50'] = data_fe['close'].rolling(window=50).mean()
data_fe['volatility10'] = data_fe['return'].rolling(window=10).std()
data_fe.dropna(inplace=True)

# # 1. Close with Moving Averages
# plt.figure(figsize=(12, 6))
# plt.plot(data_fe['date'], data_fe['close'], label='Close', color='black')
# plt.plot(data_fe['date'], data_fe['ma10'], label='MA10', color='blue', linestyle='--')
# plt.plot(data_fe['date'], data_fe['ma50'], label='MA50', color='red', linestyle=':')
# plt.title("Close Price with MA10 & MA50")
# plt.xlabel("Date")
# plt.ylabel("Price")
# plt.legend()
# plt.grid(True)
# plt.show()

# # 2. Daily Returns
# plt.figure(figsize=(12, 6))
# plt.plot(data_fe['date'], data_fe['return'], color='darkgreen')
# plt.title("Daily Returns Over Time")
# plt.xlabel("Date")
# plt.ylabel("Return")
# plt.grid(True)
# plt.show()

# # 3. Rolling Volatility
# plt.figure(figsize=(12, 6))
# plt.plot(data_fe['date'], data_fe['volatility10'], color='orange')
# plt.title("10-Day Rolling Volatility")
# plt.xlabel("Date")
# plt.ylabel("Volatility")
# plt.grid(True)
# plt.show()

# # 4. Correlation of Engineered Features
# engineered_vars = data_fe[['close', 'close_lag1', 'close_lag2', 'return', 'ma10', 'ma50', 'volatility10']]
# corr_matrix_eng = engineered_vars.corr()
# plt.figure(figsize=(10, 8))
# sns.heatmap(corr_matrix_eng, annot=True, cmap='coolwarm', fmt=".2f", square=True)
# plt.title("Feature Engineered Correlation")
# plt.show()

# Optional: Export for classification
data_fe['class'] = np.where(data_fe['return'] > 0, 'Up', 'Down')
data_fe.drop(columns=['close'], inplace=True)
data_fe.to_csv("classification_data.csv", index=False)

# === PART 3: LSTM Implementation ===
# Reset to use original 'close' for LSTM
lstm_data = data_fe.copy()
lstm_data['close'] = data_clean.loc[data_fe.index, 'close']

# Select and scale features
lstm_features = ['close', 'return', 'ma10', 'ma50', 'volatility10']
scaler = StandardScaler()
scaled_data = scaler.fit_transform(lstm_data[lstm_features])

# Create LSTM sequences
def create_lstm_dataset(data, look_back=10):
    X, y = [], []
    for i in range(len(data) - look_back):
        X.append(data[i:i + look_back])
        y.append(data[i + look_back, 0])  # target = 'close'
    return np.array(X), np.array(y)


#according to grid seach regression
look_back = 20
X, y = create_lstm_dataset(scaled_data, look_back)

# Train-test split
train_size = int(len(X) * 0.8)
X_train, X_test = X[:train_size], X[train_size:]
y_train, y_test = y[:train_size], y[train_size:]

model = Sequential()
model.add(LSTM(units=64, input_shape=(X.shape[1], X.shape[2])))
model.add(Dropout(0.2))
model.add(Dense(1))
model.compile(loss='mean_squared_error', optimizer='adam')
# Train model
history = model.fit(
    X_train, y_train,
    epochs=50,
    batch_size=16,
    validation_split=0.2,
    verbose=1
)

# Predict
y_pred = model.predict(X_test)

# Evaluation
rmse = sqrt(mean_squared_error(y_test, y_pred))
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\n----- LSTM Model Performance -----")
print(f"RMSE: {rmse:.4f}")
print(f"MAE: {mae:.4f}")
print(f"R-squared: {r2:.4f}")

# Plot predicted vs actual
plt.figure(figsize=(10, 6))
plt.plot(y_test, label='Actual', color='black', alpha=0.6)
plt.plot(y_pred, label='Predicted', color='dodgerblue')
plt.title("LSTM: Actual vs Predicted Close Prices")
plt.xlabel("Time Step")
plt.ylabel("Normalized Price")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

