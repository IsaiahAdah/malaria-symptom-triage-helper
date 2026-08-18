# MalariaCheck — Malaria Symptom Triage Helper

**Fellow:** Isaiah Adah (FE/23/67085780)
**Track:** AI & Machine Learning, NextGen Cohort (AI-12)
**Center:** Omni Digital Media Institute

## What this is
An AI-powered symptom triage tool that takes a patient's reported symptoms
and basic risk factors, estimates malaria risk as a percentage, assigns a
Low/Medium/High/Urgent risk band, and explains which symptoms drove the
result. Built to support (not replace) community health workers doing
initial screening ahead of RDT/lab confirmation.

## How it works
1. `generate_dataset.py` creates a **documented synthetic** dataset
   (`malaria_symptom_dataset.csv`, 3,000 simulated patients). Real,
   patient-level malaria symptom datasets with confirmed outcomes are not
   publicly available for Nigeria, so symptom probabilities and risk
   weighting are based on documented clinical facts about malaria
   presentation (WHO / NCDC): fever as the hallmark symptom, chills/headache/
   sweating co-occurring with fever, longer symptom duration raising risk,
   and children under 5 and pregnant women as documented high-risk groups.
   See the docstring in that file for the full methodology.
2. `train_model.py` label-encodes categorical fields and trains a
   RandomForestClassifier (96% test accuracy) to predict malaria likelihood,
   saving the model and encoders as `.pkl` files.
3. `risk_calc.py` converts the model's probability into a risk band and
   recommended action, and generates plain-language explanations.
4. `malaria_triage.py` is the Streamlit app: patient symptom form → Assess
   Malaria Risk → risk verdict, score, feature-importance chart, explanation
   bullets, and a data summary table.

## Files
- `generate_dataset.py` — synthetic dataset generator (documented methodology)
- `malaria_symptom_dataset.csv` — the generated dataset
- `train_model.py` — trains the model and saves encoders/model
- `le_*.pkl` — label encoders for categorical fields
- `malaria_risk_model.pkl` — trained RandomForestClassifier
- `feature_cols.pkl` — feature column order used by the model
- `risk_calc.py` — risk banding and explanation logic
- `malaria_triage.py` — the Streamlit app
- `feature_importances.csv` — exported feature importances

## How to run
```
pip install streamlit pandas scikit-learn joblib matplotlib
streamlit run malaria_triage.py
```

## Limitations
- Trained on synthetic, not real patient, data — intended to demonstrate
  the triage pipeline and technique, not for real clinical use without
  retraining on verified data.
- Does not replace laboratory testing (RDT/microscopy) or a clinician's
  judgment; it is a decision-support and prioritization aid.
