# Disease-analysis-
# AI-Based Parkinson's Disease Prediction System Using Machine Learning

An end-to-end AI/ML web application for early Parkinson's disease risk screening using biomedical voice measurements from the [UCI Oxford Parkinson's Disease Detection Dataset](https://archive.ics.uci.edu/dataset/174/parkinsons) (Little et al., 2007; CC BY 4.0).

## Features
- **Multi-Model ML Pipeline:** Implements, tunes (5-fold Stratified CV + GridSearchCV), and compares **Decision Tree, KNN, SVM, Random Forest, and XGBoost** against a majority-class baseline across Accuracy, Precision, Recall, F1-Score, and ROC-AUC.
- **Database Management:** Normalized SQLite relational database (`patients` and `predictions` tables) managed via SQLAlchemy ORM with full Create, Read, and Delete operations.
- **Full-Stack Web Application:** FastAPI REST backend with Pydantic validation + a minimalist HTML/CSS/JS frontend featuring 1-click sample patient presets, live risk prediction, patient history, and a model comparison dashboard.
- **Automated Testing:** 6-test `pytest` suite verifying API health, model metrics, validation, ML inference, and database persistence.

## Project Structure
```text
parkinsons-ai-project/
├── ml/              # Dataset, EDA, training/evaluation scripts, saved .pkl artifacts & charts
├── backend/         # FastAPI server (main.py) & SQLAlchemy SQLite schema (database.py)
├── frontend/        # Minimalist web UI (index.html)
├── tests/           # Automated pytest suite (test_app.py)
└── requirements.txt # Pinned Python dependencies