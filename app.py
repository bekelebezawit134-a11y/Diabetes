import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score


import joblib   #  to load objects saved with joblib.

# Load dataset
df = pd.read_csv("Diabetes-dataset.csv")
X = df.drop(["Outcome", "Id"], axis=1)
y = df["Outcome"]

# Display first rows
print(df.head())

# Dataset information
print(df.info())

# Check missing values
print(df.isnull().sum())

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# Train model
model = RandomForestClassifier()
model.fit(X_train_scaled, y_train)


# 8. MODEL EVALUATION
# =========================================
y_pred = model.predict(X_test_scaled)
print("\nAccuracy Score:")
print(accuracy_score(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Save model + scaler using joblib
joblib.dump(model, "diabetes_model.pkl")
joblib.dump(scaler, "scaler.pkl")

print("Model trained and saved successfully!")