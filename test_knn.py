import joblib
import pandas as pd

model = joblib.load("knn_model.pkl")
scaler = joblib.load("scaler.pkl")

sample = pd.DataFrame([[90, 42, 43, 20.5, 80, 6.5, 200]],
                      columns=["N","P","K","temperature","humidity","ph","rainfall"])

sample_scaled = scaler.transform(sample)
prediction = model.predict(sample_scaled)

print("KNN Recommended Crop:", prediction[0])
