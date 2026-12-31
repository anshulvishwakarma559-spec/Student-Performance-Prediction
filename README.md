# Student Performance Prediction System
## 🚀 Live Demo

[Click Here to Open Student Performance Prediction System](https://student-performance-prediction-nrbdci8o2twrvad8fp9a5u.streamlit.app/)
## Project Overview
Student Performance Prediction System is a Machine Learning-based web application that predicts students' final academic grades using their academic and personal information.

The system uses Machine Learning algorithms to analyze student data and estimate the final grade (G3) on a scale of 0 to 20.

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Matplotlib
- Seaborn
- Joblib

## Machine Learning Models
1. Linear Regression
2. Random Forest Regressor

Random Forest is selected as the final prediction model because it performed better on the test dataset.

## Model Performance

| Metric | Linear Regression | Random Forest |
|---|---:|---:|
| MAE | 1.348 | 0.997 |
| RMSE | 2.121 | 1.634 |
| R² Score | 0.781 | 0.870 |

**5-Fold Cross-Validation R² Score:** 0.882

## Dataset
- Dataset: Student Performance Dataset
- Records: 395
- Attributes: 33
- Target Variable: G3 (Final Grade)
- Grade Scale: 0–20

The dataset contains student information such as study time, previous grades, absences, failures and other attributes.

## Features
- School
- Gender
- Age
- Address
- Mother's Education
- Study Time
- Past Failures
- Absences
- First Period Grade (G1)
- Second Period Grade (G2)

## Application Features
- Interactive Streamlit dashboard
- Student information input form
- Final grade prediction
- Dataset overview
- Model performance comparison
- Student feedback collection interface

## How to Run the Project

### 1. Clone the Repository
```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the Application
```bash
streamlit run app.py
```

## Project Structure
```text
student_performance_prediction/
├── dataset/
│   └── student-mat.csv
├── app.py
├── model_training.py
├── predict.py
├── train_model.py
├── student_performance_model.pkl
├── feature_columns.pkl
├── requirements.txt
├── README.md
└── .gitignore
```

## Dataset Source
UCI Machine Learning Repository – Student Performance Dataset.

## Disclaimer
This project uses a Portuguese student performance dataset. Its predictions are based on patterns in that dataset and should not be treated as validated predictions for students from other education systems.

## Developed By
Student Performance Prediction System – Minor Project
