# Stock Market Analysis and Prediction
**CSC 5800 – Machine Learning | Wayne State University**
*Muhammad Umar Khan*

A machine learning project analyzing and predicting S&P 500 stock prices using LSTM (Long Short-Term Memory) and Support Vector Machine (SVM) models. The project explores both regression and classification formulations, compares raw vs. feature-engineered data, and uses grid search to tune hyperparameters for both models.



---

## Dataset

**CNNPred Dataset** – sourced from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/554/cnnpred+cnn+based+stock+market+prediction+using+a+diverse+set+of+variables).

This project focuses on the **S&P 500** data file, which contains ~1,985 daily records across 84 features including technical indicators, commodity prices, international market indices, and treasury bill rates.

**Preprocessing steps:**
- Reformatted and sorted dates chronologically
- Dropped rows with missing/NaN values
- Applied feature engineering: lagged close prices, daily returns, MA10/MA50, 10-day rolling volatility
- Generated a discretized classification dataset (Up/Down labels) exported as `classification_data.csv`

---

## Models

### LSTM (Long Short-Term Memory)
- Tested as both a **regression** model (predicting close price) and a **classifier** (Up/Down direction)
- Grid search across look_back, units, dropout, batch size, and learning rate
- Best regression parameters: `look_back=20, units=64, dropout=0.2, batch_size=16, lr=0.001`
- Achieved **RMSE: 0.0452, MAE: 0.0347, R²: 0.9826** on the test set

### SVM (Support Vector Machine)
- Tested as both **SVR** (regression) and **SVC** (classification)
- Grid search across C, gamma, and kernel (linear, poly, rbf) using `GridSearchCV`
- Best parameters: `kernel=linear, C=100, gamma=scale`
- Achieved **99.1% classification accuracy** and **R²: 0.9991** on regression

---

## Results Summary

| Model | Accuracy | Precision | F1-Score | RMSE | R² |
|---|---|---|---|---|---|
| SVM (linear, C=100) | 99.1% | 99.2% | 99.2% | 3.8805 | 0.9991 |
| LSTM (best regression) | 56.62% | 56.72% | 0.7059 | 0.0452 | 0.9826 |

SVM with a linear kernel outperformed LSTM across nearly all metrics, suggesting the S&P 500 data (after feature engineering and cleaning) exhibits a largely linear trend that SVM is well-suited to capture.

---

## Requirements

```
pandas
numpy
matplotlib
seaborn
scikit-learn
tensorflow / keras
keras-tuner
scipy
```

Install with:
```bash
pip install pandas numpy matplotlib seaborn scikit-learn tensorflow keras-tuner scipy
```

---

## Notes

- File paths in the scripts reference a local Windows path (`C:/Users/umark/...`) — update these to match your own environment before running.
- LSTM and SVM experiments were run as separate programs; the classification variant used `classification_data.csv` while the regression variant used the processed S&P CSV directly.
