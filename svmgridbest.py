# === Import Libraries ===
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split, GridSearchCV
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

# === Feature Engineering ===
data['close_lag1'] = data['close'].shift(1)
data['close_lag2'] = data['close'].shift(2)
data['return'] = (data['close'] - data['close_lag1']) / data['close_lag1']
data['ma10'] = data['close'].rolling(window=10).mean()
data['ma50'] = data['close'].rolling(window=50).mean()
data['volatility10'] = data['return'].rolling(window=10).std()
data.dropna(inplace=True)
data['class'] = np.where(data['return'] > 0, 'Up', 'Down')

# === Select Features and Target ===
features = ['close_lag1', 'close_lag2', 'return', 'ma10', 'ma50', 'volatility10']
X = data[features]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# =============================
# ✅ PART A: SVM REGRESSION
# =============================
y_reg = data['close']
X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(X_scaled, y_reg, test_size=0.2, shuffle=False)

# Grid Search for SVR
svr_params = {
    'C': [1, 10, 100],
    'gamma': ['scale',0.01, 0.1, 0.5],
    'kernel': ['rbf','poly','linear']
}
grid_svr = GridSearchCV(SVR(), svr_params, cv=3, scoring='neg_mean_squared_error', verbose=1, n_jobs=-1)
grid_svr.fit(X_train_r, y_train_r)

# Best SVR model
best_svr = grid_svr.best_estimator_
y_pred_r = best_svr.predict(X_test_r)

# Evaluation
rmse = np.sqrt(mean_squared_error(y_test_r, y_pred_r))
mae = mean_absolute_error(y_test_r, y_pred_r)
r2 = r2_score(y_test_r, y_pred_r)

print("\n=== Best SVR Parameters ===")
print(grid_svr.best_params_)

print("\n=== SVM Regression Results ===")
print(f"RMSE      : {rmse:.4f}")
print(f"MAE       : {mae:.4f}")
print(f"R-squared : {r2:.4f}")

plt.figure(figsize=(10, 6))
plt.plot(y_test_r.values, label='Actual', color='black', alpha=0.6)
plt.plot(y_pred_r, label='Predicted', color='blue',linestyle='--')
plt.title("SVM Regression - Actual vs Predicted Close Prices")
plt.xlabel("Index")
plt.ylabel("Price")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# =============================
# ✅ PART B: SVM CLASSIFICATION
# =============================
y_clf = data['class']
le = LabelEncoder()
y_encoded = le.fit_transform(y_clf)
X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(X_scaled, y_encoded, test_size=0.2, shuffle=False)

# Grid Search for SVC
svc_params = {
    'C': [1,10,100],
    'gamma': ['scale', 0.01, 0.1,0.5],
    'kernel': ['rbf','poly','linear']
    
}
grid_svc = GridSearchCV(SVC(), svc_params, cv=3, scoring='accuracy', verbose=1, n_jobs=-1)
grid_svc.fit(X_train_c, y_train_c)

# Best SVC model
best_svc = grid_svc.best_estimator_
y_pred_c = best_svc.predict(X_test_c)

# Evaluation
acc = accuracy_score(y_test_c, y_pred_c)
prec = precision_score(y_test_c, y_pred_c)
rec = recall_score(y_test_c, y_pred_c)
f1 = f1_score(y_test_c, y_pred_c)
report = classification_report(y_test_c, y_pred_c, target_names=le.classes_)

print("\n=== Best SVC Parameters ===")
print(grid_svc.best_params_)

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
