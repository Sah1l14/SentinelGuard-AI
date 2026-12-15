
import os
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score
)
import joblib

# Create required folders
os.makedirs("data", exist_ok=True)
os.makedirs("models", exist_ok=True)

# Reproducible synthetic dataset
np.random.seed(42)

number_of_transactions = 10000

amount = np.random.exponential(
    scale=1500,
    size=number_of_transactions
)

hour = np.random.randint(
    0, 24,
    size=number_of_transactions
)

account_age_days = np.random.randint(
    1, 3000,
    size=number_of_transactions
)

transactions_last_24h = np.random.poisson(
    3,
    size=number_of_transactions
)

international = np.random.binomial(
    1, 0.15,
    size=number_of_transactions
)

unusual_location = np.random.binomial(
    1, 0.12,
    size=number_of_transactions
)

# Create fraud probability using transaction patterns
risk_score = (
    (amount > 5000) * 0.25
    + (hour <= 5) * 0.15
    + (transactions_last_24h > 6) * 0.20
    + international * 0.20
    + unusual_location * 0.25
    + (account_age_days < 30) * 0.15
)

fraud_probability = np.clip(
    risk_score,
    0.01,
    0.95
)

is_fraud = np.random.binomial(
    1,
    fraud_probability
)

# Create DataFrame
data = pd.DataFrame({
    "amount": amount.round(2),
    "hour": hour,
    "account_age_days": account_age_days,
    "transactions_last_24h": transactions_last_24h,
    "international": international,
    "unusual_location": unusual_location,
    "is_fraud": is_fraud
})

# Save dataset
data.to_csv(
    "data/transactions.csv",
    index=False
)

print("Synthetic transaction dataset created!")
print("Total transactions:", len(data))
print("Fraud transactions:", int(data["is_fraud"].sum()))
print("Normal transactions:", int((data["is_fraud"] == 0).sum()))

# Prepare model data
X = data.drop("is_fraud", axis=1)
y = data["is_fraud"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Train Random Forest model
model = RandomForestClassifier(
    n_estimators=150,
    max_depth=12,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

print("\nTraining fraud detection model...")
model.fit(X_train, y_train)

# Evaluate model
predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)[:, 1]

print("\nClassification Report:")
print(classification_report(y_test, predictions))

print("Confusion Matrix:")
print(confusion_matrix(y_test, predictions))

if len(np.unique(y_test)) == 2:
    print("ROC-AUC:", round(
        roc_auc_score(y_test, probabilities), 4
    ))

# Save trained model
joblib.dump(
    model,
    "models/fraud_model.pkl"
)

print("\nModel saved successfully!")
print("Location: models/fraud_model.pkl")
