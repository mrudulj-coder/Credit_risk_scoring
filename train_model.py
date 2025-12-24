import pandas as pd
import numpy as np
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

# Load dataset
df = pd.read_csv("data/Loan_Default.csv")

TARGET_COL = "Status"

# ❗ Only drop rows where target is missing
df = df.dropna(subset=[TARGET_COL])

# Separate features and target
X = df.drop(TARGET_COL, axis=1)
y = df[TARGET_COL]

# Keep only numeric features
X = X.select_dtypes(include=[np.number])

# ✅ Fill missing values instead of dropping rows
X = X.fillna(X.median())

# Debug check (VERY IMPORTANT)
print("Class distribution after preprocessing:")
print(y.value_counts())

# Train-test split (preserve class balance)
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train model
model = LogisticRegression(max_iter=1000, class_weight="balanced")
model.fit(X_train_scaled, y_train)

# Evaluate
print("\n📊 Credit Risk Model Performance:\n")
print(classification_report(y_test, model.predict(X_test_scaled)))

# Save model bundle
os.makedirs("model", exist_ok=True)
joblib.dump(
    {
        "model": model,
        "scaler": scaler,
        "features": X.columns.tolist()
    },
    "model/credit_model.pkl"
)

print("\n✅ Credit risk model trained and saved successfully")
