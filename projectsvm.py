# === Import Libraries ===
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)
from sklearn.svm import SVR, SVC

# === Load and Prepare Dataset ===
data = pd.read_csv("Processed_S&P.csv")
data.columns = data.columns.str.lower()
data['date'] = pd.to_datetime(data['date'])
data = data.sort_values('date')

# === Check and Clean Missing Values ===
missing_summary = data.isna().sum()
print("Missing value count:")
print(missing_summary[missing_summary > 0])
data_clean = data.dropna()

# === PART 1: Visualizations without Feature Engineering ===
# plt.figure(figsize=(12, 6))
# plt.plot(data_clean['date'], data_clean['close'], color='steelblue')
# plt.title("S&P 500 Close Price Over Time")
# plt.xlabel("Date")
# plt.ylabel("Close Price")
# plt.grid(True)
# plt.show()

# plt.figure(figsize=(12, 6))
# plt.plot(data_clean['date'], data_clean['volume'], color='darkgreen')
# plt.title("Trading Volume Over Time")
# plt.xlabel("Date")
# plt.ylabel("Volume")
# plt.grid(True)
# plt.show()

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

# plt.figure(figsize=(12, 6))
# plt.plot(data_fe['date'], data_fe['return'], color='darkgreen')
# plt.title("Daily Returns Over Time")
# plt.xlabel("Date")
# plt.ylabel("Return")
# plt.grid(True)
# plt.show()

# plt.figure(figsize=(12, 6))
# plt.plot(data_fe['date'], data_fe['volatility10'], color='orange')
# plt.title("10-Day Rolling Volatility")
# plt.xlabel("Date")
# plt.ylabel("Volatility")
# plt.grid(True)
# plt.show()

# engineered_vars = data_fe[['close', 'close_lag1', 'close_lag2', 'return', 'ma10', 'ma50', 'volatility10']]
# corr_matrix_eng = engineered_vars.corr()
# plt.figure(figsize=(10, 8))
# sns.heatmap(corr_matrix_eng, annot=True, cmap='coolwarm', fmt=".2f", square=True)
# plt.title("Feature Engineered Correlation")
# plt.show()

# === Prepare Data for Models ===
data_fe['class'] = np.where(data_fe['return'] > 0, 'Up', 'Down')
features = ['close_lag1', 'close_lag2', 'return', 'ma10', 'ma50', 'volatility10']
X = data_fe[features]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# === --------------------- PART A: SVM Regression --------------------- ===
y_reg = data_fe['close']
X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(X_scaled, y_reg, test_size=0.2, shuffle=False)

svm_reg = SVR(kernel='linear', C=100, gamma='scale')
svm_reg.fit(X_train_r, y_train_r)
y_pred_r = svm_reg.predict(X_test_r)

rmse = np.sqrt(mean_squared_error(y_test_r, y_pred_r))
mae = mean_absolute_error(y_test_r, y_pred_r)
r2 = r2_score(y_test_r, y_pred_r)

print("\n=== SVM Regression Results ===")
print(f"RMSE      : {rmse:.4f}")
print(f"MAE       : {mae:.4f}")
print(f"R-squared : {r2:.4f}")

plt.figure(figsize=(10, 6))
plt.plot(y_test_r.values, label='Actual', color='black', alpha=0.6)
plt.plot(y_pred_r, label='Predicted', color='blue')
plt.title("SVM Regression - Actual vs Predicted Close Prices")
plt.xlabel("Index")
plt.ylabel("Price")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# === --------------------- PART B: SVM Classification --------------------- ===
y_clf = data_fe['class']
le = LabelEncoder()
y_encoded = le.fit_transform(y_clf)

X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(X_scaled, y_encoded, test_size=0.2, shuffle=False)

svm_clf = SVC(kernel='linear', C=100, gamma='scale')
svm_clf.fit(X_train_c, y_train_c)
y_pred_c = svm_clf.predict(X_test_c)

acc = accuracy_score(y_test_c, y_pred_c)
prec = precision_score(y_test_c, y_pred_c)
rec = recall_score(y_test_c, y_pred_c)
f1 = f1_score(y_test_c, y_pred_c)
report = classification_report(y_test_c, y_pred_c, target_names=le.classes_)

print("\n=== SVM Classification Results ===")
print(f"Accuracy :  {acc:.4f}")
print(f"Precision:  {prec:.4f}")
print(f"Recall   :  {rec:.4f}")
print(f"F1 Score :  {f1:.4f}")
print("\nClassification Report:")
print(report)

cm = confusion_matrix(y_test_c, y_pred_c)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=le.classes_, yticklabels=le.classes_)
plt.title("SVM Classification - Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.show()
