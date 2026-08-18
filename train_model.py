"""
train_model.py

Trains the Malaria Risk model and saves the label encoders + model as .pkl
files, following the same pattern as the Doceat (diet) and GlycoAID
(diabetes) projects: LabelEncoders per categorical field + a trained
classifier + a feature-importance chart for explainability.
"""

import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

df = pd.read_csv("malaria_symptom_dataset.csv")

categorical_cols = {
    "AgeGroup": "le_age_group.pkl",
    "Gender": "le_gender.pkl",
    "PregnancyStatus": "le_pregnancy.pkl",
    "State": "le_state.pkl",
    "Fever": "le_fever.pkl",
    "Chills": "le_chills.pkl",
    "Headache": "le_headache.pkl",
    "Vomiting": "le_vomiting.pkl",
    "Fatigue": "le_fatigue.pkl",
    "JointPain": "le_jointpain.pkl",
    "Sweating": "le_sweating.pkl",
}

encoders = {}
for col, fname in categorical_cols.items():
    le = LabelEncoder()
    df[col + "_enc"] = le.fit_transform(df[col])
    encoders[col] = le
    joblib.dump(le, fname)

feature_cols = [c + "_enc" if c in categorical_cols else c for c in
                ["Age", "AgeGroup", "Gender", "PregnancyStatus", "State",
                 "Fever", "FeverDurationDays", "Chills", "Headache",
                 "Vomiting", "Fatigue", "JointPain", "Sweating"]]

X = df[feature_cols]
y = df["MalariaPositive"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

model = RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42)
model.fit(X_train, y_train)

preds = model.predict(X_test)
acc = accuracy_score(y_test, preds)
print(f"Test Accuracy: {acc:.3f}")
print(classification_report(y_test, preds))

joblib.dump(model, "malaria_risk_model.pkl")
joblib.dump(feature_cols, "feature_cols.pkl")

# Save feature importances for the "Why This Prediction Was Made" chart
importances = pd.Series(model.feature_importances_, index=feature_cols).sort_values(ascending=False)
importances.to_csv("feature_importances.csv")
print(importances)
