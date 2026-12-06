
# ============================================
# STUDENT ACADEMIC PERFORMANCE PREDICTION
# ============================================

import joblib
import pandas as pd
from pathlib import Path

# STEP 1: LOAD THE SAVED MODEL

project_folder = Path(__file__).resolve().parent

model_path = (
    project_folder
    / "models"
    / "student_performance_model.pkl"
)

model = joblib.load(model_path)

print("\n======================================")
print("   STUDENT PERFORMANCE PREDICTION")
print("======================================")

print("\nPlease enter the student's details:\n")

# STEP 2: COLLECT STUDENT DETAILS

student = {
    "school": input("School (GP/MS): ").strip(),
    "sex": input("Sex (F/M): ").strip(),
    "age": int(input("Age: ")),
    "address": input("Address (U/R): ").strip(),
    "famsize": input("Family size (GT3/LE3): ").strip(),
    "Pstatus": input("Parent status (T/A): ").strip(),

    "Medu": int(input("Mother's education (0-4): ")),
    "Fedu": int(input("Father's education (0-4): ")),

    "Mjob": input("Mother's job (teacher/health/services/at_home/other): ").strip(),
    "Fjob": input("Father's job (teacher/health/services/at_home/other): ").strip(),

    "reason": input("Reason (home/reputation/course/other): ").strip(),
    "guardian": input("Guardian (mother/father/other): ").strip(),

    "traveltime": int(input("Travel time (1-4): ")),
    "studytime": int(input("Study time (1-4): ")),
    "failures": int(input("Past class failures (0 or more): ")),

    "schoolsup": input("School support (yes/no): ").strip(),
    "famsup": input("Family support (yes/no): ").strip(),
    "paid": input("Paid classes (yes/no): ").strip(),
    "activities": input("Extra activities (yes/no): ").strip(),
    "nursery": input("Attended nursery (yes/no): ").strip(),
    "higher": input("Wants higher education (yes/no): ").strip(),
    "internet": input("Internet access (yes/no): ").strip(),
    "romantic": input("Romantic relationship (yes/no): ").strip(),

    "famrel": int(input("Family relationship quality (1-5): ")),
    "freetime": int(input("Free time (1-5): ")),
    "goout": int(input("Going out with friends (1-5): ")),
    "Dalc": int(input("Workday alcohol consumption (1-5): ")),
    "Walc": int(input("Weekend alcohol consumption (1-5): ")),
    "health": int(input("Health status (1-5): ")),
    "absences": int(input("Number of absences: "))
}

# STEP 3: CONVERT DETAILS INTO DATAFRAME

student_data = pd.DataFrame([student])

# STEP 4: PREDICT STUDENT RESULT

prediction = model.predict(student_data)

# STEP 5: DISPLAY RESULT

print("\n======================================")
print("          PREDICTION RESULT")
print("======================================")

if prediction[0] == 1:
    print("Student Result: PASS")
else:
    print("Student Result: FAIL")

print("======================================")
print("\nPrediction completed successfully!")
