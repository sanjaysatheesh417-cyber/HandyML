import csv
import os

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from features import normalize_features

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_FILE = os.path.join(PROJECT_DIR, "data", "gestures.csv")
MODEL_FILE = os.path.join(PROJECT_DIR, "models", "gesture_model.pkl")

X = []
y = []

with open(DATA_FILE, newline="") as file:
    reader = csv.DictReader(file)
    feature_columns = [column for column in reader.fieldnames if column != "label"]

    for row in reader:
        raw_features = [float(row[column]) for column in feature_columns]
        X.append(normalize_features(raw_features))
        y.append(row["label"])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

predictions = model.predict(X_test)

print(f"Samples loaded: {len(X)}")
print(f"Test accuracy: {accuracy_score(y_test, predictions):.2%}")
print("\nResults by gesture:")
print(classification_report(y_test, predictions))

os.makedirs(os.path.dirname(MODEL_FILE), exist_ok=True)
joblib.dump({"model": model, "feature_columns": feature_columns}, MODEL_FILE)

print(f"Model saved to: {MODEL_FILE}")