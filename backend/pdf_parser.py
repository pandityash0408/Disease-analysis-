import io
import re
from typing import Any, Dict

from pypdf import PdfReader


def _extract_float(text: str, patterns: list[str]):
    """Searches text using multiple label patterns and returns the first matched float."""
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            try:
                return float(match.group(1))
            except ValueError:
                continue
    return None


def parse_lab_report_pdf(pdf_bytes: bytes) -> Dict[str, Any]:
    """Extracts text, patient metadata, and Diabetes/Heart biomarkers from a PDF lab report."""
    reader = PdfReader(io.BytesIO(pdf_bytes))
    full_text = "\n".join((page.extract_text() or "") for page in reader.pages)

    # Extract basic patient info if available
    name_match = re.search(r"Patient\s*Name\s*[:\-]\s*([A-Za-z .]+)", full_text, re.IGNORECASE)
    gender_match = re.search(r"(?:Gender|Sex)\s*[:\-]\s*(Male|Female|Other)", full_text, re.IGNORECASE)
    age_val = _extract_float(full_text, [r"\bAge\s*[:\-]\s*(\d+(?:\.\d+)?)"])

    patient_name = name_match.group(1).strip() if name_match else "PDF Lab Patient"
    gender = gender_match.group(1).strip().title() if gender_match else "Male"
    age = int(age_val) if age_val is not None else 45

    # Handle standard "120/80" blood pressure format as well as single numbers
    bp_slash = re.search(r"(?:Blood\s*Pressure|Resting\s*BP|BP)\s*[:\-]\s*(\d+)\s*/\s*(\d+)", full_text, re.IGNORECASE)
    systolic_bp = float(bp_slash.group(1)) if bp_slash else _extract_float(
        full_text, [r"(?:Resting\s*BP|trestbps|Systolic\s*BP|Blood\s*Pressure)\s*[:\-]\s*(\d+(?:\.\d+)?)"]
    )
    diastolic_bp = float(bp_slash.group(2)) if bp_slash else _extract_float(
        full_text, [r"(?:Diastolic\s*BP|Blood\s*Pressure|BP)\s*[:\-]\s*(\d+(?:\.\d+)?)"]
    )

    # Extract Diabetes biomarkers
    glucose = _extract_float(
        full_text,
        [r"(?:Fasting\s*Glucose|Blood\s*Glucose|Plasma\s*Glucose|Glucose)\s*[:\-]\s*(\d+(?:\.\d+)?)"],
    )
    diabetes_raw = {
        "Pregnancies": _extract_float(full_text, [r"Pregnancies\s*[:\-]\s*(\d+(?:\.\d+)?)"]),
        "Glucose": glucose,
        "BloodPressure": diastolic_bp,
        "SkinThickness": _extract_float(full_text, [r"(?:Skin\s*Thickness|SkinThickness)\s*[:\-]\s*(\d+(?:\.\d+)?)"]),
        "Insulin": _extract_float(full_text, [r"(?:Serum\s*Insulin|Insulin)\s*[:\-]\s*(\d+(?:\.\d+)?)"]),
        "BMI": _extract_float(full_text, [r"(?:Body\s*Mass\s*Index|BMI)\s*[:\-]\s*(\d+(?:\.\d+)?)"]),
        "DiabetesPedigreeFunction": _extract_float(
            full_text, [r"(?:Diabetes\s*Pedigree(?:\s*Function)?|DPF)\s*[:\-]\s*(\d+(?:\.\d+)?)"]
        ),
        "Age": float(age) if age_val is not None else None,
    }
    extracted_diabetes = {k: v for k, v in diabetes_raw.items() if v is not None}

    # Extract Heart Disease biomarkers
    sex_num = 1.0 if gender.lower() == "male" else 0.0
    fbs_val = _extract_float(full_text, [r"(?:Fasting\s*Blood\s*Sugar\s*>\s*120|FBS\s*Flag|fbs)\s*[:\-]\s*(\d)"])
    if fbs_val is None and glucose is not None:
        fbs_val = 1.0 if glucose > 120 else 0.0

    heart_raw = {
        "age": float(age) if age_val is not None else None,
        "sex": sex_num if gender_match else None,
        "cp": _extract_float(full_text, [r"(?:Chest\s*Pain\s*Type|cp)\s*[:\-]\s*(\d+(?:\.\d+)?)"]),
        "trestbps": systolic_bp,
        "chol": _extract_float(full_text, [r"(?:Total\s*Cholesterol|Serum\s*Cholesterol|Cholesterol|chol)\s*[:\-]\s*(\d+(?:\.\d+)?)"]),
        "fbs": fbs_val,
        "restecg": _extract_float(full_text, [r"(?:Resting\s*ECG|restecg)\s*[:\-]\s*(\d+(?:\.\d+)?)"]),
        "thalach": _extract_float(full_text, [r"(?:Max\s*Heart\s*Rate|Heart\s*Rate|thalach)\s*[:\-]\s*(\d+(?:\.\d+)?)"]),
        "exang": _extract_float(full_text, [r"(?:Exercise\s*Angina|exang)\s*[:\-]\s*(\d+(?:\.\d+)?)"]),
        "oldpeak": _extract_float(full_text, [r"(?:ST\s*Depression|Oldpeak)\s*[:\-]\s*(\d+(?:\.\d+)?)"]),
        "slope": _extract_float(full_text, [r"(?:ST\s*Slope|Slope)\s*[:\-]\s*(\d+(?:\.\d+)?)"]),
        "ca": _extract_float(full_text, [r"(?:Major\s*Vessels|ca)\s*[:\-]\s*(\d+(?:\.\d+)?)"]),
        "thal": _extract_float(full_text, [r"(?:Thalassemia|Thal)\s*[:\-]\s*(\d+(?:\.\d+)?)"]),
    }
    extracted_heart = {k: v for k, v in heart_raw.items() if v is not None}

    return {
        "patient_info": {"patient_name": patient_name, "age": age, "gender": gender},
        "extracted_diabetes": extracted_diabetes,
        "extracted_heart": extracted_heart,
        "raw_text_preview": full_text[:400].strip(),
    }