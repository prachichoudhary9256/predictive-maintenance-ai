
import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)
# =====================================
# 1. PROJECT INITIALIZATION
# =====================================

print("\n===================================")
print("   PREDICTIVE MAINTENANCE AI")
print("===================================\n")

np.random.seed(42)

# =====================================
# 2. GENERATE MACHINE SENSOR DATA
# =====================================

n = 1000

data = {
    "temperature": np.random.uniform(40, 110, n),
    "vibration": np.random.uniform(0.1, 7.0, n),
    "pressure": np.random.uniform(20, 100, n),
    "machine_age": np.random.randint(1, 21, n)
}

df = pd.DataFrame(data)

# =====================================
# 3. GENERATE FAILURE LABELS
# =====================================

df["failure"] = (
    (df["temperature"] > 90) |
    (df["vibration"] > 5.2) |
    (df["pressure"] < 30) |
    (df["machine_age"] > 17)
).astype(int)

# Save dataset
df.to_csv("machine_data.csv", index=False)

print("Machine sensor dataset created!")
print(df.head())

# =====================================
# 4. PREPARE TRAINING DATA
# =====================================

X = df.drop("failure", axis=1)
y = df["failure"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# =====================================
# 5. TRAIN AI MODEL
# =====================================

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

print("\nAI model training completed!")

# =====================================
# 6. TEST MODEL
# =====================================

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)
precision = precision_score(y_test, predictions)
recall = recall_score(y_test, predictions)
f1 = f1_score(y_test, predictions)

print("\nMODEL PERFORMANCE")
print("Accuracy:", round(accuracy * 100, 2), "%")
print("Precision:", round(precision * 100, 2), "%")
print("Recall:", round(recall * 100, 2), "%")
print("F1 Score:", round(f1 * 100, 2), "%")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))
print("\nModel Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, predictions))

# =====================================
# 7. SAVE TRAINED MODEL
# =====================================

joblib.dump(model, "maintenance_model.pkl")
model_metrics = {
    "accuracy": accuracy,
    "precision": precision,
    "recall": recall,
    "f1_score": f1,
    "confusion_matrix": confusion_matrix(y_test, predictions).tolist()
}
model_metrics["feature_importance"] = dict(
    zip(
        X.columns.tolist(),
        model.feature_importances_.tolist()
    )
)
joblib.dump(model_metrics, "model_metrics.pkl")
print("\nAI model saved successfully!")

# =====================================
# 8. PREDICT MACHINE HEALTH
# =====================================

new_machine = pd.DataFrame([{
    "temperature": 95,
    "vibration": 6.0,
    "pressure": 25,
    "machine_age": 15
}])

result = model.predict(new_machine)[0]

probability = model.predict_proba(new_machine)[0][1]

print("\n===================================")
print("       MACHINE HEALTH REPORT")
print("===================================")

print("Temperature:", new_machine.iloc[0]["temperature"])
print("Vibration:", new_machine.iloc[0]["vibration"])
print("Pressure:", new_machine.iloc[0]["pressure"])
print("Machine Age:", new_machine.iloc[0]["machine_age"])

print("Failure Risk:", round(probability * 100, 2), "%")

if result == 1:
    print("STATUS: HIGH FAILURE RISK")
    print("Recommendation: Inspect and maintain machine.")
else:
    print("STATUS: LOW FAILURE RISK")
    print("Recommendation: Continue routine monitoring.")

print("\nPROJECT EXECUTION COMPLETED!")
