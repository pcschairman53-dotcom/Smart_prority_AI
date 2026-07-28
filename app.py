import joblib

model = joblib.load("priority_model.pkl")
task_encoder = joblib.load("task_encoder.pkl")
category_encoder = joblib.load("category_encoder.pkl")
priority_encoder = joblib.load("priority_encoder.pkl")

print("Model Loaded Successfully!")
# Sample Input
task = "Invoice"
category = "Finance"
priority = "High"
deadline = 3
estimated_time = 5

# Encode text values
task_encoded = task_encoder.transform([task])[0]
category_encoded = category_encoder.transform([category])[0]
priority_encoded = priority_encoder.transform([priority])[0]

# Predict
prediction = model.predict([[task_encoded,
                             category_encoded,
                             priority_encoded,
                             deadline,
                             estimated_time]])

print("Predicted Priority Score:", prediction[0])