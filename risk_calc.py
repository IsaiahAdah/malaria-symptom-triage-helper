"""
risk_calc.py

Helper functions for deriving risk bands and human-readable explanations
from model inputs and prediction probabilities.
"""

def risk_band(probability):
    """Map a malaria-positive probability (0-1) to an action band."""
    pct = probability * 100
    if pct >= 80:
        return "Urgent", "Seek testing and treatment within 24 hours."
    elif pct >= 55:
        return "High", "Visit a clinic for malaria testing within 1-2 days."
    elif pct >= 30:
        return "Medium", "Monitor symptoms closely; test if they persist or worsen."
    else:
        return "Low", "Symptoms are less consistent with malaria; monitor and rest."


def build_explanation(inputs):
    """
    Build plain-language bullet explanations based on documented clinical
    thresholds, similar in spirit to GlycoAID's 'Why Was This Prediction Made?'
    section.
    inputs: dict with keys Age, AgeGroup, Gender, PregnancyStatus, State,
            Fever, FeverDurationDays, Chills, Headache, Vomiting, Fatigue,
            JointPain, Sweating
    """
    bullets = []

    if inputs["Fever"] == "Yes":
        bullets.append("Fever is present, the hallmark symptom of malaria.")
    if inputs["FeverDurationDays"] >= 3:
        bullets.append(
            f"Symptoms have lasted {inputs['FeverDurationDays']} days; "
            "durations of 3+ days without treatment raise risk."
        )
    if inputs["Chills"] == "Yes" and inputs["Sweating"] == "Yes":
        bullets.append("Chills and sweating together match the classic malaria fever cycle.")
    elif inputs["Chills"] == "Yes":
        bullets.append("Chills are present, commonly co-occurring with malaria fever.")
    if inputs["Vomiting"] == "Yes":
        bullets.append("Vomiting is present, associated with more severe presentations.")
    if inputs["AgeGroup"] == "Under 5":
        bullets.append("Patient is under 5, a documented high-risk group for severe malaria.")
    if inputs["PregnancyStatus"] == "Yes":
        bullets.append("Patient is pregnant, a documented high-risk group for malaria complications.")
    if inputs["JointPain"] == "Yes" or inputs["Headache"] == "Yes":
        bullets.append("Joint pain and/or headache add to the overall symptom burden.")

    if not bullets:
        bullets.append("Few classic malaria symptoms were reported, lowering the estimated risk.")

    return bullets
