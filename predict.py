
import pandas as pd
import joblib

model = joblib.load("student_performance_model.pkl")

print("Student Performance Prediction System")
print("--------------------------------------")
print("Model Loaded Successfully!")

print("\nEnter Student Details:")

# Categorical Input Validation
while True:
    school = input("School (GP/MS): ").upper()
    if school in ["GP", "MS"]:
        break
    print("Invalid input! Enter GP or MS.")

while True:
    sex = input("Sex (M/F): ").upper()
    if sex in ["M", "F"]:
        break
    print("Invalid input! Enter M or F.")

while True:
    address = input("Address (U/R): ").upper()
    if address in ["U", "R"]:
        break
    print("Invalid input! Enter U or R.")

# Numeric Input Validation
def get_integer(prompt, minimum, maximum=None):
    while True:
        try:
            value = int(input(prompt))

            if value < minimum:
                print(f"Enter a value >= {minimum}.")
            elif maximum is not None and value > maximum:
                print(f"Enter a value <= {maximum}.")
            else:
                return value

        except ValueError:
            print("Invalid input! Enter a whole number.")

age = get_integer("Age: ", 15, 25)
Medu = get_integer("Mother's Education (0-4): ", 0, 4)
studytime = get_integer("Study Time (1-4): ", 1, 4)
failures = get_integer("Past Failures (0-3): ", 0, 3)
absences = get_integer("Absences: ", 0)
G1 = get_integer("First Period Grade (0-20): ", 0, 20)
G2 = get_integer("Second Period Grade (0-20): ", 0, 20)

# Create Input DataFrame
student_data = pd.DataFrame([{
    "school": school,
    "sex": sex,
    "age": age,
    "address": address,
    "Medu": Medu,
    "studytime": studytime,
    "failures": failures,
    "absences": absences,
    "G1": G1,
    "G2": G2
}])

# Prediction
prediction = model.predict(student_data)[0]

prediction = max(0, min(20, prediction))

print("\nStudent Performance Prediction")
print("--------------------------------")
print("Predicted Final Grade (G3):", round(prediction, 2), "/ 20")
