import joblib
import numpy as np

svm = joblib.load("svm_model.pkl")
le = joblib.load("label_encoder.pkl")
scaler = joblib.load("scaler.pkl")

# Example input
input_data = np.array([[90, 40, 40, 20, 80, 6.5, 200]])

input_scaled = scaler.transform(input_data)

pred = svm.predict(input_scaled)

crop = le.inverse_transform(pred)

print("Recommended Crop (SVM):", crop[0])
