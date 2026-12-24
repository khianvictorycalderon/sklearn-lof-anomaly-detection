
import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import LocalOutlierFactor
from sklearn.metrics import classification_report, confusion_matrix


DATASET_PATH = "dataset/creditcard.csv"
MODEL_SAVE_PATH = "models/bank_transaction_lof_model.pkl"

N_NEIGHBORS = 20
CONTAMINATION = 0.001


# Loading dataset
print("Preparing dataset...")

df = pd.read_csv(DATASET_PATH)


# Data validation
if df.empty:
    raise ValueError("Dataset is empty.")

if "Class" not in df.columns:
    raise ValueError("Dataset must contain a Class column.")

if df.isna().any().any():
    raise ValueError("Dataset contains missing values.")


# Features and target
# Class is excluded from training.
# It is only used for evaluation.

feature_columns = [
    column
    for column in df.columns
    if column != "Class"
]

X = df[feature_columns]
y = df["Class"]


# Train / test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# Feature scaling
print("Scaling transaction features...")

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# LOF configuration
n_neighbors = min(
    N_NEIGHBORS,
    len(X_train_scaled) - 1
)


# Machine learning model
print("Training the LOF anomaly detection model...")

model = LocalOutlierFactor(
    n_neighbors=n_neighbors,
    contamination=CONTAMINATION,
    metric="minkowski",
    novelty=True,
    n_jobs=-1
)


# Training
model.fit(X_train_scaled)


# Evaluation
print("\nEvaluating LOF model...")

predictions = model.predict(X_test_scaled)

# Convert LOF predictions:
# 1 = Normal
# -1 = Anomaly
# Convert to dataset labels:
# 0 = Legitimate
# 1 = Fraud

predicted_classes = (
    predictions == -1
).astype(int)


print("\nConfusion Matrix:")

print(
    confusion_matrix(
        y_test,
        predicted_classes
    )
)


print("\nClassification Report:")

print(
    classification_report(
        y_test,
        predicted_classes,
        zero_division=0
    )
)


# Anomaly distribution
normal_count = (
    predicted_classes == 0
).sum()

anomaly_count = (
    predicted_classes == 1
).sum()

print(f"Total test transactions: {len(predictions)}")
print(f"Normal transactions: {normal_count}")
print(f"Anomalous transactions: {anomaly_count}")


# Save model components
print("\nSaving model...")

os.makedirs(
    "models",
    exist_ok=True
)

model_bundle = {
    "scaler": scaler,
    "lof": model,
    "features": feature_columns,
    "n_neighbors": n_neighbors,
    "contamination": CONTAMINATION
}

joblib.dump(
    model_bundle,
    MODEL_SAVE_PATH
)

print(f"Model saved to: {MODEL_SAVE_PATH}")