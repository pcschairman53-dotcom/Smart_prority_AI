from fastapi import FastAPI
import joblib

app = FastAPI(title="Smart Priority AI")

# Load Model
model = joblib.load("priority_model.pkl")
task_encoder = joblib.load("task_encoder.pkl")
category_encoder = joblib.load("category_encoder.pkl")
priority_encoder = joblib.load("priority_encoder.pkl")

@app.get("/")
def home():
    return {"message": "Smart Priority AI API Running"}

@app.get("/predict")
def predict(
    task: str,
    category: str,
    priority: str,
    deadline: int,
    estimated_time: int
):
    task_encoded = task_encoder.transform([task])[0]
    category_encoded = category_encoder.transform([category])[0]
    priority_encoded = priority_encoder.transform([priority])[0]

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