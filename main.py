from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import joblib

app = FastAPI(title="Smart Priority AI")

# CORS Configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://smart-priority-ai.vercel.app",
        "http://localhost:3000",
        "http://localhost:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load ML Model & Encoders
model = joblib.load("priority_model.pkl")
task_encoder = joblib.load("task_encoder.pkl")
category_encoder = joblib.load("category_encoder.pkl")
priority_encoder = joblib.load("priority_encoder.pkl")


@app.get("/")
def home():
    return {
        "message": "Smart Priority AI API Running"
    }


@app.get("/predict")
def predict(
    task: str,
    category: str,
    priority: str,
    deadline: int,
    estimated_time: int
):

    # Safe fallback for unknown Task
    if task not in task_encoder.classes_:
        print(f"Unknown task: {task}")
        task = task_encoder.classes_[0]

    # Safe fallback for unknown Category
    if category not in category_encoder.classes_:
        print(f"Unknown category: {category}")
        category = category_encoder.classes_[0]

    # Safe fallback for unknown Priority
    if priority not in priority_encoder.classes_:
        print(f"Unknown priority: {priority}")
        priority = priority_encoder.classes_[0]

    # Encode values
    task_encoded = task_encoder.transform([task])[0]
    category_encoded = category_encoder.transform([category])[0]
    priority_encoded = priority_encoder.transform([priority])[0]

    # ML Prediction
    score = model.predict([[
        task_encoded,
        category_encoded,
        priority_encoded,
        deadline,
        estimated_time
    ]])[0]

    return {
        "predicted_priority_score": float(score)
    }
