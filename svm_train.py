import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

# Load data
data = pd.read_csv("Crop_recommendation.csv")

X = data.drop("label", axis=1)
y = data["label"]

# Encode labels
le = LabelEncoder()
y = le.fit_transform(y)

# Scale features
scaler = StandardScaler()
X = scaler.fit_transform(X)

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
svm = SVC(kernel="rbf")
svm.fit(X_train, y_train)

# Accuracy
pred = svm.predict(X_test)
print("SVM Accuracy:", accuracy_score(y_test, pred))

# Save model
joblib.dump(svm, "svm_model.pkl")
joblib.dump(le, "svm_encoder.pkl")

joblib.dump(scaler, "scaler.pkl")
