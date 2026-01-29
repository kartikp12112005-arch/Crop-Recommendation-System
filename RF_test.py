import joblib
import pandas as pd

model = joblib.load("RF_model.pkl")

sample = pd.DataFrame([[90, 42, 43, 20.5, 80, 6.5, 200]],
                      columns=["N","P","K","temperature","humidity","ph","rainfall"])

prediction = model.predict(sample)

print("Recommended Crop:", prediction[0])
