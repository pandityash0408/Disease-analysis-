import os
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

OUTPUT_DIR = "sample_pdfs"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def create_report(filename, title, lines):
    path = os.path.join(OUTPUT_DIR, filename)
    c = canvas.Canvas(path, pagesize=A4)
    width, height = A4

    c.setFont("Helvetica-Bold", 16)
    c.drawString(60, height - 70, "CITY CLINICAL DIAGNOSTICS - LAB REPORT")
    c.setFont("Helvetica-Bold", 12)
    c.drawString(60, height - 100, title)
    c.line(60, height - 110, width - 60, height - 110)

    c.setFont("Helvetica", 11)
    y = height - 140
    for line in lines:
        c.drawString(60, y, line)
        y -= 22

    c.save()
    print(f"Created: {path}")


create_report(
    "sample_diabetes_report.pdf",
    "Metabolic & Blood Glucose Panel",
    [
        "Patient Name: Rajesh Verma",
        "Age: 54",
        "Gender: Male",
        "Pregnancies: 0",
        "Fasting Glucose: 185 mg/dL",
        "Blood Pressure: 138/88 mmHg",
        "Skin Thickness: 35 mm",
        "Serum Insulin: 210 mu U/mL",
        "BMI: 34.8 kg/m2",
        "Diabetes Pedigree Function: 0.82",
    ],
)

create_report(
    "sample_heart_report.pdf",
    "Cardiac & Lipid Profile Report",
    [
        "Patient Name: Suresh Nair",
        "Age: 62",
        "Gender: Male",
        "Chest Pain Type: 4",
        "Resting BP: 160 mmHg",
        "Total Cholesterol: 286 mg/dL",
        "Fasting Blood Sugar > 120: 1",
        "Resting ECG: 2",
        "Max Heart Rate: 108 bpm",
        "Exercise Angina: 1",
        "ST Depression: 2.6",
        "ST Slope: 2",
        "Major Vessels: 2",
        "Thalassemia: 7",
    ],
)

create_report(
    "sample_healthy_report.pdf",
    "Comprehensive Preventive Health Checkup",
    [
        "Patient Name: Ananya Kapoor",
        "Age: 31",
        "Gender: Female",
        "Pregnancies: 1",
        "Fasting Glucose: 88 mg/dL",
        "Blood Pressure: 114/72 mmHg",
        "Skin Thickness: 20 mm",
        "Serum Insulin: 75 mu U/mL",
        "BMI: 22.1 kg/m2",
        "Diabetes Pedigree Function: 0.25",
        "Chest Pain Type: 1",
        "Total Cholesterol: 175 mg/dL",
        "Resting ECG: 0",
        "Max Heart Rate: 174 bpm",
        "Exercise Angina: 0",
        "ST Depression: 0.0",
        "ST Slope: 1",
        "Major Vessels: 0",
        "Thalassemia: 3",
    ],
)