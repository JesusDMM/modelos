from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import joblib
from pydantic import BaseModel
import pandas as pd

app = FastAPI(
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
    root_path="/api"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["POST", "GET", "OPTIONS", "PUT"],
    allow_headers=["Content-Type", "X-CSRF-Token"],
    allow_credentials=True,
)

rf_loaded = joblib.load("rf_student_passfail.pkl")
features_columns = joblib.load("rf_features.pkl")

model_regresion = joblib.load("linear_regression_student.pkl")
feature_columns_regresion = joblib.load("linear_features.pkl")

modelo_dropout = joblib.load("modelo_dropout.pkl")
features_columns_dropout = joblib.load("modelo_dropout_features.pkl")

class StudentData(BaseModel):
    Gender: str
    Study_Hours_per_Week: float
    Attendance_Rate: float
    Past_Exam_Scores: float
    Parental_Education_Level: str
    Internet_Access_at_Home: str
    Extracurricular_Activities: str

class StudentGrades(BaseModel):
    G1: float
    G2: float
    studytime: float
    failures: float
    absences: float
    
class DropoutStudent(BaseModel):
    Daytime_evening_attendance: int
    Gender: int
    Scholarship_holder: int
    International: int
    Debtor: int
    Displaced: int
    Educational_special_needs: int

@app.post("/predict-pass")
def predict(data: StudentData):

    df = pd.DataFrame([data.dict()])

    df_dummies = pd.get_dummies(df, drop_first=True)

    for col in features_columns:
        if col not in df_dummies.columns:
            df_dummies[col] = 0

    df_dummies = df_dummies[features_columns]

    pred = rf_loaded.predict(df_dummies)[0]

    return {
        "prediction": int(pred),  # 0 = Fail, 1 = Pass
        "meaning": "Pass" if pred == 1 else "Fail"
    }

@app.post("/predict-grade")
def predict_grade(data: StudentGrades):

    G1_scaled = (data.G1 / 10.0) * 19.0
    G2_scaled = (data.G2 / 10.0) * 19.0

    new_row = pd.DataFrame({
        "G1": [G1_scaled],
        "G2": [G2_scaled],
        "studytime": [data.studytime],
        "failures": [data.failures],
        "absences": [data.absences]
    })

    new_row = new_row[feature_columns_regresion]

    prediction_orig = model_regresion.predict(new_row)[0]

    prediction_0_10 = (prediction_orig / 19.0) * 10.0

    return {
        "prediction_0_10": float(prediction_0_10),
    }

@app.post("/predict-dropout")
def predict_dropout(data: DropoutStudent):

    df = pd.DataFrame([{
        "Daytime/evening attendance": data.Daytime_evening_attendance,
        "Gender": data.Gender,
        "Scholarship holder": data.Scholarship_holder,
        "International": data.International,
        "Debtor": data.Debtor,
        "Displaced": data.Displaced,
        "Educational special needs": data.Educational_special_needs
    }])

    for col in features_columns_dropout:
        if col not in df.columns:
            df[col] = 0

    df = df[features_columns_dropout]

    pred = modelo_dropout.predict(df)[0]

    meaning = "No Dropout" if pred == 1 else "Dropout"

    return {
        "prediction": meaning,
    }
