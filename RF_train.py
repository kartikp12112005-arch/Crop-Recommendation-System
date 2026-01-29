import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

data = pd.read_csv("Crop_recommendation.csv")

X = data[["N","P","K","temperature","humidity","ph","rainfall"]]
y = data["label"]

le = LabelEncoder()
y_encoded = le.fit_transform(y)

X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)

pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("rf", RandomForestClassifier(n_estimators=200, random_state=42))
])

pipeline.fit(X_train, y_train)

pred = pipeline.predict(X_test)
print("RF Accuracy:", accuracy_score(y_test, pred))

joblib.dump(pipeline, "rf_model.pkl")
joblib.dump(le, "rf_encoder.pkl")

