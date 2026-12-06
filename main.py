
import pandas as pd
from pathlib import Path

# Find the project folder
project_folder = Path(__file__).resolve().parent

# Find the dataset
file_path = project_folder / "data" / "student-mat.csv"

# Read the dataset
data = pd.read_csv(file_path, sep=";")

# Display the first 5 student records
print("\nSTUDENT PERFORMANCE DATASET")
print(data.head())

# Display the number of rows and columns
print("\nDATASET SIZE:")
print(data.shape)

# Display all column names
print("\nCOLUMN NAMES:")
print(data.columns.tolist())

print("\nDataset loaded successfully!")

# STEP 4: DATASET EXPLORATION

# Display dataset information
print("\nDATASET INFORMATION:")
data.info()

# Check for missing values
print("\nMISSING VALUES:")
print(data.isnull().sum())

# Display statistical information
print("\nSTATISTICAL SUMMARY:")
print(data.describe())

# Display student final grades
print("\nFINAL GRADES (G3):")
print(data["G3"].head(10))

# STEP 5: DATA VISUALIZATION

import matplotlib.pyplot as plt
import seaborn as sns

# Set graph style
sns.set_style("whitegrid")

# Create histogram of final grades
plt.figure(figsize=(8, 5))

sns.histplot(data["G3"], bins=11, kde=True)

plt.title("Distribution of Student Final Grades")
plt.xlabel("Final Grade (G3)")
plt.ylabel("Number of Students")

plt.show()


# STEP 6: CREATE PASS AND FAIL CATEGORIES

# 1 means Pass, 0 means Fail
data["result"] = (data["G3"] >= 10).astype(int)

# Display student grades and results
print("\nSTUDENT PASS/FAIL RESULTS:")
print(data[["G3", "result"]].head(10))

# Count passed and failed students
print("\nPASS AND FAIL COUNT:")
print(data["result"].value_counts())

# Display total students
print("\nRESULT SUMMARY:")
print("Passed students:", (data["result"] == 1).sum())
print("Failed students:", (data["result"] == 0).sum())

# STEP 7: PREPARE DATA FOR MACHINE LEARNING

from sklearn.model_selection import train_test_split

# Create input data (X)
X = data.drop(columns=["G1", "G2", "G3", "result"])

# Create output data (y)
y = data["result"]

# Divide data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Display the dataset sizes
print("\nMACHINE LEARNING DATA PREPARATION")

print("Total records:", len(data))
print("Training records:", len(X_train))
print("Testing records:", len(X_test))

print("Input features:", X.shape[1])

print("\nData preparation completed successfully!")

# STEP 7: PREPARE DATA FOR MACHINE LEARNING

from sklearn.model_selection import train_test_split

# Create input data (X)
X = data.drop(columns=["G1", "G2", "G3", "result"])

# Create output data (y)
y = data["result"]

# Divide data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Display dataset sizes
print("\nMACHINE LEARNING DATA PREPARATION")

print("Total records:", len(data))
print("Training records:", len(X_train))
print("Testing records:", len(X_test))

print("Input features:", X.shape[1])

print("\nData preparation completed successfully!")

# STEP 8: TRAIN LOGISTIC REGRESSION MODEL

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Identify numerical and categorical columns
numerical_columns = X.select_dtypes(include=["int64", "float64"]).columns
categorical_columns = X.select_dtypes(
    include=["object", "str", "string"]
).columns

# Prepare numerical data
numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Prepare categorical data
categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Combine data preparation methods
preprocessor = ColumnTransformer([
    ("num", numerical_pipeline, numerical_columns),
    ("cat", categorical_pipeline, categorical_columns)
])

# Create the machine learning model
model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000))
])

# Train the model
model.fit(X_train, y_train)

print("\nLOGISTIC REGRESSION MODEL TRAINED SUCCESSFULLY!")

# Predict student results
y_pred = model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nMODEL ACCURACY:")
print("Accuracy:", round(accuracy * 100, 2), "%")

# STEP 9: TRAIN LOGISTIC REGRESSION MODEL

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Create Logistic Regression model
model = LogisticRegression(max_iter=1000)

# Train the model
mmodel = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000))
])

model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000))
])

model.fit(X_train, y_train)

print("\nLOGISTIC REGRESSION MODEL TRAINED SUCCESSFULLY!")

# Predict results for testing data
y_pred = model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nMODEL ACCURACY:")
print("Accuracy:", accuracy * 100, "%")
# STEP 9: CONFUSION MATRIX

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# Calculate confusion matrix
cm = confusion_matrix(y_test, y_pred)

print("\nCONFUSION MATRIX:")
print(cm)

# Display confusion matrix graph
display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Fail", "Pass"]
)

display.plot(cmap="Blues")

plt.title("Student Performance Prediction - Confusion Matrix")
plt.show()
# STEP 10: CLASSIFICATION REPORT

from sklearn.metrics import classification_report

# Generate classification report
report = classification_report(
    y_test,
    y_pred,
    target_names=["Fail", "Pass"]
)

print("\nCLASSIFICATION REPORT:")
print(report)

print("\nMODEL EVALUATION COMPLETED SUCCESSFULLY!")
# STEP 11: COMPARE MACHINE LEARNING MODELS

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Create different machine learning models
models = {
    "Logistic Regression": model,
    "Decision Tree": Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", DecisionTreeClassifier(random_state=42))
    ]),
    "Random Forest": Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=100,
            random_state=42
        ))
    ])
}

# Train and compare models
print("\nMACHINE LEARNING MODEL COMPARISON")

for name, current_model in models.items():

    current_model.fit(X_train, y_train)

    predictions = current_model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    print(name, "Accuracy:", round(accuracy * 100, 2), "%")

print("\nMODEL COMPARISON COMPLETED SUCCESSFULLY!")

# STEP 12: SAVE THE MACHINE LEARNING MODEL

import joblib
from pathlib import Path

# Create models folder path
model_folder = Path(__file__).resolve().parent / "models"
model_folder.mkdir(parents=True, exist_ok=True)

# Select Random Forest model
best_model = models["Random Forest"]

# Save the trained model
model_path = model_folder / "student_performance_model.pkl"

joblib.dump(best_model, model_path)

print("\nMODEL SAVED SUCCESSFULLY!")
print("Model location:", model_path)