
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# -----------------------------------
# 1. LOAD DATASET
# -----------------------------------

df = pd.read_csv("dataset/student-mat.csv", sep=";")

print("Dataset Loaded Successfully!")
print("Dataset Shape:", df.shape)

# -----------------------------------
# LOAD VERIFIED FEEDBACK DATA
# -----------------------------------

import os

feedback_file = "feedback_data.csv"

if os.path.exists(feedback_file) and os.path.getsize(feedback_file) > 0:

    try:
        feedback_df = pd.read_csv(feedback_file)

        if not feedback_df.empty and "G3" in feedback_df.columns:

            print("\nFeedback Records Found:", len(feedback_df))

            df = pd.concat(
                [df, feedback_df],
                ignore_index=True
            )

            print("Original + Feedback Dataset Shape:", df.shape)

        else:
            print("\nNo Valid Feedback Records Found.")

    except pd.errors.EmptyDataError:
        print("\nFeedback File is Empty. Using Original Dataset.")

else:
    print("\nNo Feedback Data Found. Using Original Dataset.")
# -----------------------------------
# 2. SELECT FEATURES
# -----------------------------------

selected_features = [
    "school",
    "sex",
    "age",
    "address",
    "Medu",
    "studytime",
    "failures",
    "absences",
    "G1",
    "G2"
]

X = df[selected_features]
y = df["G3"]

categorical_features = ["school", "sex", "address"]

numerical_features = [
    "age",
    "Medu",
    "studytime",
    "failures",
    "absences",
    "G1",
    "G2"
]

# -----------------------------------
# 3. TRAIN TEST SPLIT
# -----------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining Records:", len(X_train))
print("Testing Records:", len(X_test))

# -----------------------------------
# 4. PREPROCESSING
# -----------------------------------

preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        ),
        (
            "numerical",
            SimpleImputer(strategy="median"),
            numerical_features
        )
    ]
)

# -----------------------------------
# 5. LINEAR REGRESSION
# -----------------------------------

lr_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", LinearRegression())
])

lr_pipeline.fit(X_train, y_train)

lr_pred = lr_pipeline.predict(X_test)

lr_mae = mean_absolute_error(y_test, lr_pred)
lr_rmse = np.sqrt(mean_squared_error(y_test, lr_pred))
lr_r2 = r2_score(y_test, lr_pred)

print("\nLINEAR REGRESSION RESULTS")
print("MAE:", lr_mae)
print("RMSE:", lr_rmse)
print("R2 Score:", lr_r2)

# -----------------------------------
# 6. RANDOM FOREST
# -----------------------------------

rf_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", RandomForestRegressor(
        n_estimators=100,
        random_state=42
    ))
])

rf_pipeline.fit(X_train, y_train)

rf_pred = rf_pipeline.predict(X_test)

rf_mae = mean_absolute_error(y_test, rf_pred)
rf_rmse = np.sqrt(mean_squared_error(y_test, rf_pred))
rf_r2 = r2_score(y_test, rf_pred)

print("\nRANDOM FOREST RESULTS")
print("MAE:", rf_mae)
print("RMSE:", rf_rmse)
print("R2 Score:", rf_r2)

# -----------------------------------
# 7. CROSS VALIDATION
# -----------------------------------

cv_scores = cross_val_score(
    rf_pipeline,
    X_train,
    y_train,
    cv=5,
    scoring="r2"
)

print("\n5-FOLD CROSS VALIDATION")
print("R2 Scores:", cv_scores)
print("Average R2 Score:", cv_scores.mean())

# -----------------------------------
# 8. SAVE BEST MODEL SAFELY
# -----------------------------------

model_file = "student_performance_model.pkl"

if os.path.exists(model_file):

    old_model = joblib.load(model_file)

    old_pred = old_model.predict(X_test)

    old_mae = mean_absolute_error(y_test, old_pred)
    old_rmse = np.sqrt(mean_squared_error(y_test, old_pred))
    old_r2 = r2_score(y_test, old_pred)

    print("\nOLD MODEL PERFORMANCE")
    print("MAE:", old_mae)
    print("RMSE:", old_rmse)
    print("R2 Score:", old_r2)

    print("\nNEW MODEL PERFORMANCE")
    print("MAE:", rf_mae)
    print("RMSE:", rf_rmse)
    print("R2 Score:", rf_r2)

    if rf_mae <= old_mae and rf_r2 >= old_r2:

        joblib.dump(rf_pipeline, model_file)
        print("\nNew Model Saved Successfully!")

    else:
        print("\nOld Model Retained. New Model did not improve performance.")

else:

    joblib.dump(rf_pipeline, model_file)
    print("\nModel Saved Successfully!")

print("\nTraining and Evaluation Completed!")