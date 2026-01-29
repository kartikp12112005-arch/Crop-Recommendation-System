# Smart Crop Recommendation System

A Machine Learning–based application that recommends the most suitable crop based on soil nutrients and climatic conditions.  
This project focuses on comparing multiple ML models to select the best-performing one for accurate crop prediction.

---

## Features
- Crop recommendation using Machine Learning
- Comparison of multiple ML models
- User-friendly interface
- Accurate prediction using soil and climate data

---

##  Machine Learning Models Used

In this project, **four different Machine Learning models** were implemented and evaluated:

- Linear Regression  
- Support Vector Machine(SVM)
- K-Nearest Neighbors (KNN)  
- Random Forest Classifier  

###  Best Performing Model
**Random Forest Classifier** performed better than the other models by providing higher accuracy and more stable predictions.

> Linear Regression showed poor performance for this classification problem and is not suitable for crop recommendation.

---

##  Input Parameters
- Nitrogen (N)
- Phosphorus (P)
- Potassium (K)
- Temperature (°C)
- Humidity (%)
- Soil pH
- Rainfall (mm)

---

## Tech Stack
- **Language:** Python  
- **Libraries:** Pandas, NumPy, Scikit-learn  
- **ML Algorithms:** LR, DT, KNN, Random Forest  
- **Framework:** Streamlit  

---
## How to Run the Project
- streamlit run app.py
