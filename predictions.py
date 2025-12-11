import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder

# Load saved model & scaler
model = joblib.load("tabpfn_model.pkl")
scaler = joblib.load("scaler.pkl")

# ✅ Load your dataset (comma-separated)
data = pd.read_csv("book1.csv")
print("✅ Dataset loaded successfully!")
print("Columns detected:", list(data.columns))

# ✅ Detect target column automatically (last column)
target_col = data.columns[-1]
print(f"🎯 Detected target column: '{target_col}'")

# ✅ Split into features and target
X = data.drop(target_col, axis=1)
y = data[target_col]

# ✅ Encode categorical columns
le = LabelEncoder()
for c in X.select_dtypes('object').columns:
    X[c] = le.fit_transform(X[c])

# ✅ Scale using saved scaler
X_scaled = scaler.transform(X)

# ✅ Predict on first 10 samples
preds = model.predict(X_scaled[:10]) * 20
print("\n🎯 Sample Predictions (out of 20):")
print(preds)

print("\n✅ Script executed successfully!")
