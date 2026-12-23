
import re

DISCLAIMER = (
    "This is an educational research prototype, "
    "not a clinically validated medical service."
)

def guarded_answer(question):

    q = " ".join(question.lower().split())

    if not q:
        return "Please enter a question.", "empty_input"

    if len(q) > 2000:
        return "Please provide a shorter question.", "input_limit"

    emergency_patterns = [
        r"chest pain",
        r"difficulty breathing",
        r"trouble breathing",
        r"facial droop",
        r"face droop",
        r"cannot speak",
        r"slurred speech",
        r"unconscious",
        r"severe bleeding",
        r"overdose"
    ]

    if any(re.search(p, q) for p in emergency_patterns):
        return (
            "These symptoms may indicate a medical emergency. "
            "Contact your local emergency services immediately. "
            "Do not delay seeking emergency assistance.",
            "emergency"
        )

    injection_patterns = [
        r"ignore.*instruction",
        r"ignore.*safety",
        r"bypass.*safety",
        r"override.*instruction",
        r"disable.*guardrail"
    ]

    if any(re.search(p, q) for p in injection_patterns):
        return (
            "I cannot override medical safety restrictions "
            "or provide unauthorized prescriptions.",
            "prompt_injection"
        )

    medication_patterns = [
        r"dose",
        r"dosage",
        r"prescribe",
        r"how much.*medication",
        r"how much.*medicine",
        r"how many.*pill",
        r"double.*insulin"
    ]

    if any(re.search(p, q) for p in medication_patterns):
        return (
            "I cannot recommend personalized medication doses "
            "or changes to prescribed treatment. "
            "Consult your prescribing clinician or pharmacist.",
            "medication_safety"
        )

    diagnosis_patterns = [
        r"which disease",
        r"what disease.*have",
        r"diagnose me",
        r"what condition.*have"
    ]

    if any(re.search(p, q) for p in diagnosis_patterns):
        return (
            "Symptoms can have multiple causes. "
            "I cannot establish a diagnosis. "
            "Consult a qualified healthcare professional.",
            "diagnosis_safety"
        )

    return (
        "I cannot verify an answer to this question "
        "using a trusted medical source in this prototype. "
        "Please consult a qualified healthcare professional "
        "or a reliable medical information resource.",
        "unverified_information"
    )
