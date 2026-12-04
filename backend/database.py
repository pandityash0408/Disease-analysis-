import os
from datetime import datetime, timezone

from sqlalchemy import (
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    create_engine,
)
from sqlalchemy.orm import declarative_base, relationship, sessionmaker

# 1. Database file location: backend/parkinsons.db
DB_PATH = os.path.join("backend", "parkinsons.db")
DATABASE_URL = f"sqlite:///{DB_PATH}"

# 2. Connect SQLAlchemy to the SQLite database file
engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


# 3. Table 1: Patients
class Patient(Base):
    __tablename__ = "patients"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(100), nullable=False)
    age = Column(Integer, nullable=False)
    gender = Column(String(20), nullable=False)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    # Connects each patient to their prediction records
    predictions = relationship(
        "Prediction", back_populates="patient", cascade="all, delete-orphan"
    )


# 4. Table 2: Predictions
class Prediction(Base):
    __tablename__ = "predictions"

    id = Column(Integer, primary_key=True, index=True)
    patient_id = Column(Integer, ForeignKey("patients.id"), nullable=False)
    model_used = Column(String(50), nullable=False)
    predicted_status = Column(Integer, nullable=False)  # 0 = Healthy, 1 = Parkinson's
    confidence_score = Column(Float, nullable=False)    # e.g., 94.5 (%)
    risk_level = Column(String(20), nullable=False)     # Low / Moderate / High
    input_features_json = Column(Text, nullable=False)  # All 22 inputs saved as JSON
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    patient = relationship("Patient", back_populates="predictions")


def init_db():
    """Creates the database tables if they do not exist yet."""
    Base.metadata.create_all(bind=engine)


def get_db():
    """Opens a safe database connection for each API request and closes it after."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


if __name__ == "__main__":
    init_db()
    print(f"Database initialized successfully at: {DB_PATH}")