
import pandas as pd

# Load student dataset
df = pd.read_csv("dataset/student-mat.csv", sep=";")

# Display first 5 records
print("First 5 Student Records:")
print(df.head())

# Display dataset information
print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

# Basic information
print("Dataset Information:")
print(df.info())

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Statistical summary
print("\nStatistical Summary:")
print(df.describe())

# Average final grade
print("\nAverage Final Grade:", df["G3"].mean())

# Grade distribution
print("\nFinal Grade Distribution:")
print(df["G3"].value_counts().sort_index())

import matplotlib.pyplot as plt

# Final Grade Distribution
plt.figure(figsize=(9, 5))

plt.hist(df["G3"], bins=20, edgecolor="black")

plt.title("Student Final Grade Distribution")
plt.xlabel("Final Grade (G3)")
plt.ylabel("Number of Students")

plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.show()

# G2 vs G3 Relationship
plt.figure(figsize=(9, 5))

plt.scatter(df["G2"], df["G3"], alpha=0.6)

plt.title("Relationship Between G2 and G3")
plt.xlabel("Second Period Grade (G2)")
plt.ylabel("Final Grade (G3)")

plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# Study Time vs Average Final Grade

studytime_avg = df.groupby("studytime")["G3"].mean()

plt.figure(figsize=(9, 5))

plt.bar(studytime_avg.index, studytime_avg.values, edgecolor="black")

plt.title("Study Time vs Average Final Grade")
plt.xlabel("Study Time (1 = Less, 4 = More)")
plt.ylabel("Average Final Grade (G3)")

plt.xticks([1, 2, 3, 4])
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.show()

# Absences vs Final Grade

plt.figure(figsize=(9, 5))

plt.scatter(df["absences"], df["G3"], alpha=0.6)

plt.title("Absences vs Final Grade")
plt.xlabel("Number of Absences")
plt.ylabel("Final Grade (G3)")

plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()


# Correlation Analysis - Heatmap

import seaborn as sns

numeric_df = df.select_dtypes(include="number")

correlation_matrix = numeric_df.corr()

plt.figure(figsize=(12, 9))

sns.heatmap(
    correlation_matrix,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5
)

plt.title("Correlation Heatmap of Student Performance")
plt.tight_layout()
plt.show()


# ==================================
# STEP 1: FEATURE SELECTION
# ==================================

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

print("\nSelected Input Features:")
print(X.head())

print("\nInput Data Shape:", X.shape)
print("Target Data Shape:", y.shape)

print("\nTarget Variable: G3")
print("Number of Features:", len(selected_features))


# ==================================
# STEP 2: CATEGORICAL DATA ENCODING
# ==================================

X_encoded = pd.get_dummies(
    X,
    columns=["school", "sex", "address"],
    drop_first=True,
    dtype=int
)

print("\nEncoded Input Features:")
print(X_encoded.head())

print("\nEncoded Data Shape:", X_encoded.shape)

print("\nEncoded Data Types:")
print(X_encoded.dtypes)
