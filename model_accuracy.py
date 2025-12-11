# ==================================================
# Model Evaluation Script (Random Forest)
# ==================================================

import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns

print("🚀 Starting Model Accuracy Evaluation...")

# Load data and model
data = pd.read_csv("book1.csv")
model = joblib.load("tabpfn_model.pkl")
scaler = joblib.load("scaler.pkl")

data = data.dropna()

# Encode categorical
le = LabelEncoder()
for col in data.select_dtypes('object').columns:
    data[col] = le.fit_transform(data[col])

X = data.drop('G3', axis=1)
y = data['G3']

# Normalize target same as training
y = (y - y.min()) / (y.max() - y.min())

# Use saved scaler
X_scaled = scaler.transform(X)

# Split
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# Predict
y_pred = model.predict(X_test)

# Evaluate
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\n===== MODEL PERFORMANCE =====")
print(f"Mean Absolute Error (MAE): {mae:.4f}")
print(f"Mean Squared Error (MSE): {mse:.4f}")
print(f"R² Score: {r2:.4f}")

plt.figure(figsize=(6,6))
sns.scatterplot(x=y_test, y=y_pred)
plt.xlabel("Actual G3 (Normalized)")
plt.ylabel("Predicted G3 (Normalized)")
plt.title("Actual vs Predicted Student Scores (Random Forest)")
plt.show()

print("\n✅ Evaluation Completed Successfully!")
