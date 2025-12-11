# ==================================================
# Student Exam Score Prediction (NO NORMALIZATION NOW)
# ==================================================

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.ensemble import GradientBoostingRegressor
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

print("🚀 Training...")

# Load dataset
data = pd.read_csv("book1.csv")
data = data.dropna()
print("✅ Dataset Loaded")

# Encode categorical features
le = LabelEncoder()
for col in data.select_dtypes('object').columns:
    data[col] = le.fit_transform(data[col])

# Split data
X = data.drop('G3', axis=1)
y = data['G3']      # ✅ No scaling on target anymore

# Scale only features
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

# Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# Train a strong model
model = GradientBoostingRegressor(
    n_estimators=1200,
    learning_rate=0.03,
    max_depth=6,
    subsample=0.9,
    random_state=42
)
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Metrics
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\n===== MODEL PERFORMANCE =====")
print(f"MAE: {mae:.3f}")
print(f"MSE: {mse:.3f}")
print(f"R² Score: {r2:.3f}")

# Save model and scaler
joblib.dump(model, "tabpfn_model.pkl")
joblib.dump(scaler, "scaler.pkl")
print("\n💾 Model & Scaler Saved")

# Plot Results
plt.figure(figsize=(6,6))
sns.scatterplot(x=y_test, y=y_pred)
plt.xlabel("Actual G3")
plt.ylabel("Predicted G3")
plt.title("Actual vs Predicted Final Grades (G3)")
plt.show()

print("✅ Training Completed Successfully!")
