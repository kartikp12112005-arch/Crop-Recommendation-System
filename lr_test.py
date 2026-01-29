import joblib
import numpy as np

lr = joblib.load("linear_model.pkl")
le = joblib.load("label_encoder.pkl")
scaler = joblib.load("scaler.pkl")

input_data = np.array([[90, 40, 40, 20, 80, 6.5, 200]])
input_scaled = scaler.transform(input_data)

pred = lr.predict(input_scaled)
pred = round(pred[0])

crop = le.inverse_transform([pred])

print("Recommended Crop (Linear Regression):", crop[0])
