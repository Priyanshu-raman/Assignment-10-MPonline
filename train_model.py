"""
train_model.py
---------------
Task 1: Data Understanding and Preprocessing
Task 2: Model Development

Loads heart.csv, explores it, splits it, trains a classification model,
evaluates it, and saves the trained model + feature schema with joblib.
"""

import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ---------------------------------------------------------------------
# Task 1: Data Understanding and Preprocessing
# ---------------------------------------------------------------------

# 1. Load the dataset using Pandas
df = pd.read_csv("heart.csv")

# 2. Display the first five records
print("=" * 60)
print("First 5 records:")
print("=" * 60)
print(df.head())

# 3. Identify numerical features and the target variable
TARGET = "target"
numerical_features = [c for c in df.columns if c != TARGET]
print("\nNumerical features:", numerical_features)
print("Target variable:", TARGET)

# 4. Check for missing values
print("\n" + "=" * 60)
print("Missing values per column:")
print("=" * 60)
print(df.isnull().sum())

# Handle missing values (simple median imputation)
df = df.fillna(df.median(numeric_only=True))
print(f"\nMissing values after imputation: {df.isnull().sum().sum()}")

# 5. Split the dataset into 80% training and 20% testing
X = df[numerical_features]
y = df[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\nTraining set size: {X_train.shape}")
print(f"Testing set size:  {X_test.shape}")

# ---------------------------------------------------------------------
# Task 2: Model Development
# ---------------------------------------------------------------------

model = RandomForestClassifier(
    n_estimators=200,
    max_depth=6,
    random_state=42,
)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print("\n" + "=" * 60)
print("Model Evaluation")
print("=" * 60)
print(f"Algorithm: Random Forest Classifier")
print(f"Accuracy Score: {accuracy:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["No Disease", "Heart Disease"]))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Save the trained model with the exact feature order it expects,
# so the API can validate/order incoming JSON correctly.
artifact = {
    "model": model,
    "feature_order": numerical_features,
    "accuracy": accuracy,
}
joblib.dump(artifact, "model.pkl")
print("\nModel saved to model.pkl")
