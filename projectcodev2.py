import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix
from keras.models import Sequential
from keras.layers import LSTM, Dense, Dropout
from keras.utils import to_categorical
from keras.optimizers import Adam
import keras_tuner as kt

# === Load Data ===
data = pd.read_csv("Processed_S&P.csv", parse_dates=['Date'])
data.columns = data.columns.str.lower()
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

# # === Classification Visualizations ===
# plt.figure(figsize=(12, 5))
# plt.plot(data['date'], data['close'], label='Close', color='black')
# plt.plot(data['date'], data['ma10'], label='MA10', linestyle='--', color='blue')
# plt.plot(data['date'], data['ma50'], label='MA50', linestyle=':', color='red')
# plt.title("Close Price with MA10 & MA50")
# plt.legend()
# plt.grid(True)
# plt.tight_layout()
# plt.show()

# plt.figure(figsize=(10, 5))
# sns.heatmap(data[['close_lag1', 'close_lag2', 'return', 'ma10', 'ma50', 'volatility10']].corr(),
#             annot=True, cmap='coolwarm')
# plt.title("Feature Correlation")
# plt.tight_layout()
# plt.show()

# === Prepare Features ===
features = ['close_lag1', 'close_lag2', 'return', 'ma10', 'ma50', 'volatility10']
X = data[features]
y = data['class']

le = LabelEncoder()
y_encoded = le.fit_transform(y)
y_categorical = to_categorical(y_encoded)

scaler = MinMaxScaler()

def create_classification_sequences(X, y, look_back=10):
    X_seq, y_seq = [], []
    for i in range(len(X) - look_back):
        X_seq.append(X[i:i+look_back])
        y_seq.append(y[i + look_back])  # label at the *next* time step
    return np.array(X_seq), np.array(y_seq)

X_scaled = scaler.fit_transform(X)
look_back = 20  #  Change this number to set your sequence length
X_seq, y_seq = create_classification_sequences(X_scaled, y_encoded, look_back)

# One-hot encode the class labels
y_categorical_seq = to_categorical(y_seq)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X_seq, y_categorical_seq, test_size=0.2, shuffle=False)

# === Manual Model (Optional) ===
model = Sequential()
model.add(LSTM(units=64, input_shape=(X_train.shape[1], X_train.shape[2]), return_sequences=False))
model.add(Dropout(0.2))
model.add(Dense(units=2, activation='softmax'))

model.compile(optimizer=Adam(learning_rate=0.001), loss='categorical_crossentropy', metrics=['accuracy'])
model.fit(X_train, y_train, epochs=50, batch_size=16, validation_data=(X_test, y_test))

# === Evaluate Model ===
y_pred_probs = model.predict(X_test)
y_pred = np.argmax(y_pred_probs, axis=1)
y_true = np.argmax(y_test, axis=1)

print("\n--- Manual Tuning Evaluation ---")
print(f"Accuracy:  {accuracy_score(y_true, y_pred):.4f}")
print(f"Precision: {precision_score(y_true, y_pred):.4f}")
print(f"Recall:    {recall_score(y_true, y_pred):.4f}")
print(f"F1 Score:  {f1_score(y_true, y_pred):.4f}")
print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=le.classes_))

# Confusion matrix
sns.heatmap(confusion_matrix(y_true, y_pred), annot=True, fmt='d', cmap='Blues',
            xticklabels=le.classes_, yticklabels=le.classes_)
plt.title("Confusion Matrix - Manual LSTM")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.show()
