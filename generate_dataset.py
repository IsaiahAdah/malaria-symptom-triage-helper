"""
generate_dataset.py

Generates a DOCUMENTED SYNTHETIC dataset for the Malaria Symptom Triage Helper.

Why synthetic data:
Real, patient-level malaria symptom datasets (with granular fields like fever
duration, chills, joint pain, etc. paired with confirmed test outcomes) are not
publicly available for Nigeria at the individual level. Aggregate case-count
data exists (NCDC, HDX) but does not give per-patient symptom combinations
needed to train a symptom -> risk classifier.

Methodology:
Each row is a simulated patient. Symptom probabilities and risk weights are
based on well-documented clinical facts about malaria presentation (WHO
malaria fact sheets, NCDC guidance):
  - Fever is the hallmark symptom (present in ~90%+ of cases).
  - Chills, headache, and sweating commonly co-occur with fever.
  - Vomiting and fatigue are common in moderate-to-severe presentations.
  - Symptom duration >= 3 days without treatment raises risk.
  - Children under 5 and pregnant women are documented high-risk groups
    (WHO / NCDC) and are weighted accordingly.
  - Residence in a high-transmission zone (most of Nigeria, especially
    southern/central states) raises baseline probability vs low-transmission
    areas.

This lets the model learn a realistic, explainable risk pattern while being
transparent that no real patient data was used. Replace this generator with
real NCDC/HDX line-list data if/when it becomes available.
"""

import numpy as np
import pandas as pd

np.random.seed(42)

N = 3000

HIGH_TRANSMISSION_STATES = [
    "Kano", "Lagos", "Rivers", "Kaduna", "Cross River", "Delta",
    "Enugu", "Benue", "Niger", "Oyo"
]
LOW_TRANSMISSION_STATES = ["FCT", "Plateau", "Jos", "Kano North"]
ALL_STATES = HIGH_TRANSMISSION_STATES + LOW_TRANSMISSION_STATES

rows = []
for _ in range(N):
    age = int(np.clip(np.random.gamma(shape=2.2, scale=14), 0, 85))
    age_group = (
        "Under 5" if age < 5 else
        "5-17" if age < 18 else
        "18-45" if age < 45 else
        "46-64" if age < 65 else "65+"
    )
    gender = np.random.choice(["Male", "Female"])
    pregnant = "Yes" if (gender == "Female" and 15 <= age <= 45 and np.random.rand() < 0.15) else "No"
    state = np.random.choice(ALL_STATES)
    high_zone = state in HIGH_TRANSMISSION_STATES

    # Base probability of true malaria exposure this episode
    base_p = 0.35 if high_zone else 0.12

    fever = np.random.rand() < (0.85 if base_p > 0.2 else 0.4)
    duration_days = int(np.clip(np.random.exponential(2.5), 0, 14)) if fever else int(np.clip(np.random.exponential(1.0), 0, 5))
    chills = np.random.rand() < (0.75 if fever else 0.15)
    headache = np.random.rand() < (0.7 if fever else 0.25)
    vomiting = np.random.rand() < (0.35 if fever else 0.08)
    fatigue = np.random.rand() < (0.65 if fever else 0.2)
    joint_pain = np.random.rand() < (0.5 if fever else 0.15)
    sweating = np.random.rand() < (0.6 if fever else 0.1)

    # Composite risk score built from documented clinical weighting
    score = 0
    score += 30 if fever else 0
    score += 12 if chills else 0
    score += 8 if headache else 0
    score += 10 if vomiting else 0
    score += 6 if fatigue else 0
    score += 6 if joint_pain else 0
    score += 6 if sweating else 0
    score += min(duration_days, 7) * 3
    score += 15 if high_zone else 0
    score += 10 if age_group == "Under 5" else 0
    score += 10 if pregnant == "Yes" else 0
    score += np.random.normal(0, 8)  # noise

    malaria_positive = 1 if score >= 55 else 0

    rows.append({
        "Age": age,
        "AgeGroup": age_group,
        "Gender": gender,
        "PregnancyStatus": pregnant,
        "State": state,
        "Fever": "Yes" if fever else "No",
        "FeverDurationDays": duration_days,
        "Chills": "Yes" if chills else "No",
        "Headache": "Yes" if headache else "No",
        "Vomiting": "Yes" if vomiting else "No",
        "Fatigue": "Yes" if fatigue else "No",
        "JointPain": "Yes" if joint_pain else "No",
        "Sweating": "Yes" if sweating else "No",
        "MalariaPositive": malaria_positive,
    })

df = pd.DataFrame(rows)
df.to_csv("malaria_symptom_dataset.csv", index=False)
print(df["MalariaPositive"].value_counts())
print(df.shape)
print(df.head())
