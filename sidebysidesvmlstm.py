import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from sklearn.svm import SVR
from math import sqrt

# === Load Dataset ===
data = pd.read_csv("C:/Users/umark/OneDrive/Desktop/Wayne State/Winter2025/CSC5800/Processed_S&P.csv")
data.columns = data.columns.str.lower()
data['date'] = pd.to_datetime(data['date'])
data = data.sort_values('date').dropna()

# === Feature Engineering ===
data['close_lag1'] = data['close'].shift(1)
data['close_lag2'] = data['close'].shift(2)
data['return'] = (data['close'] - data['close_lag1']) / data['close_lag1']
data['ma10'] = data['close'].rolling(window=10).mean()
data['ma50'] = data['close'].rolling(window=50).mean()
data['volatility10'] = data['return'].rolling(window=10).std()
data.dropna(inplace=True)

# === Feature Scaling ===
features = ['close', 'return', 'ma10', 'ma50', 'volatility10']
scaler = StandardScaler()
scaled_data = scaler.fit_transform(data[features])

# === LSTM Dataset Creation ===
def create_lstm_dataset(data, look_back=20):
    X, y = [], []
    for i in range(len(data) - look_back):
        X.append(data[i:i + look_back])
        y.append(data[i + look_back, 0])  # target: 'close'
    return np.array(X), np.array(y)

look_back = 20
X_lstm, y_lstm = create_lstm_dataset(scaled_data, look_back)

# === Split LSTM Data ===
train_size = int(len(X_lstm) * 0.8)
X_train_lstm, X_test_lstm = X_lstm[:train_size], X_lstm[train_size:]
y_train_lstm, y_test_lstm = y_lstm[:train_size], y_lstm[train_size:]

# === Build & Train LSTM Model ===
model = Sequential([
    LSTM(64, input_shape=(X_train_lstm.shape[1], X_train_lstm.shape[2])),
    Dropout(0.2),
    Dense(1)
])
model.compile(optimizer='adam', loss='mean_squared_error')
model.fit(X_train_lstm, y_train_lstm, epochs=50, batch_size=16, validation_split=0.2, verbose=1)

# === LSTM Evaluation ===
y_pred_lstm = model.predict(X_test_lstm)
rmse_lstm = sqrt(mean_squared_error(y_test_lstm, y_pred_lstm))
mae_lstm = mean_absolute_error(y_test_lstm, y_pred_lstm)
r2_lstm = r2_score(y_test_lstm, y_pred_lstm)

print("\n=== LSTM Regression Performance ===")
print(f"RMSE     : {rmse_lstm:.4f}")
print(f"MAE      : {mae_lstm:.4f}")
print(f"R-squared: {r2_lstm:.4f}")

# === SVM Dataset Prep (align with LSTM) ===
X_svm = scaled_data[look_back:]
y_svm = data['close'].values[look_back:]
X_train_svm, X_test_svm, y_train_svm, y_test_svm = train_test_split(X_svm, y_svm, test_size=0.2, shuffle=False)

# === Train SVM Model ===
svm = SVR(kernel='linear', C=100)
svm.fit(X_train_svm, y_train_svm)
y_pred_svm = svm.predict(X_test_svm)

# === SVM Evaluation ===
rmse_svm = sqrt(mean_squared_error(y_test_svm, y_pred_svm))
mae_svm = mean_absolute_error(y_test_svm, y_pred_svm)
r2_svm = r2_score(y_test_svm, y_pred_svm)

print("\n=== SVM Regression Performance ===")
print(f"RMSE     : {rmse_svm:.4f}")
print(f"MAE      : {mae_svm:.4f}")
print(f"R-squared: {r2_svm:.4f}")

# === Visualization: LSTM vs SVM ===
plt.figure(figsize=(14, 6))

# Plot LSTM Predictions
plt.subplot(1, 2, 1)
plt.plot(y_test_lstm, label='Actual', color='black', alpha=0.6)
plt.plot(y_pred_lstm, label='LSTM Prediction', color='dodgerblue')
plt.title("LSTM: Actual vs Predicted")
plt.xlabel("Time Step")
plt.ylabel("Close Price (normalized)")
plt.legend()
plt.grid(True)

# Plot SVM Predictions
plt.subplot(1, 2, 2)
plt.plot(y_test_svm, label='Actual', color='black', alpha=0.6)
plt.plot(y_pred_svm, label='SVM Prediction', color='orange',linestyle='--')
plt.title("SVM: Actual vs Predicted")
plt.xlabel("Time Step")
plt.ylabel("Close Price")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()
