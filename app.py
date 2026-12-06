
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# -----------------------------------
# PAGE CONFIGURATION
# -----------------------------------

st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="wide"
)

# -----------------------------------
# LOAD TRAINED MODEL
# -----------------------------------

project_folder = Path(__file__).resolve().parent
model_path = project_folder / "models" / "student_performance_model.pkl"

st.title("🎓 Student Academic Performance Prediction")
st.write(
    "Enter the student's academic and personal details "
    "to predict their academic result."
)

# -----------------------------------
# STUDENT INPUT FORM
# -----------------------------------

with st.form("student_prediction_form"):

    st.header("1. Student Information")

    col1, col2 = st.columns(2)

    with col1:
        school = st.selectbox("School", ["GP", "MS"])
        sex = st.selectbox("Gender", ["F", "M"])
        age = st.number_input("Age", min_value=15, max_value=22, value=18)
        address = st.selectbox("Address", ["U", "R"])
        famsize = st.selectbox("Family Size", ["GT3", "LE3"])
        Pstatus = st.selectbox("Parent Status", ["T", "A"])

    with col2:
        Medu = st.selectbox("Mother's Education", [0, 1, 2, 3, 4])
        Fedu = st.selectbox("Father's Education", [0, 1, 2, 3, 4])
        Mjob = st.selectbox(
            "Mother's Job",
            ["teacher", "health", "services", "at_home", "other"]
        )
        Fjob = st.selectbox(
            "Father's Job",
            ["teacher", "health", "services", "at_home", "other"]
        )
        reason = st.selectbox(
            "Reason for Choosing School",
            ["home", "reputation", "course", "other"]
        )
        guardian = st.selectbox(
            "Guardian",
            ["mother", "father", "other"]
        )

    st.header("2. Academic Information")

    col1, col2 = st.columns(2)

    with col1:
        traveltime = st.selectbox("Travel Time (1-4)", [1, 2, 3, 4])
        studytime = st.selectbox("Study Time (1-4)", [1, 2, 3, 4])
        failures = st.number_input(
            "Past Class Failures",
            min_value=0,
            max_value=10,
            value=0
        )

    with col2:
        schoolsup = st.selectbox("School Support", ["yes", "no"])
        famsup = st.selectbox("Family Support", ["yes", "no"])
        paid = st.selectbox("Paid Classes", ["yes", "no"])
        activities = st.selectbox("Extra Activities", ["yes", "no"])
        nursery = st.selectbox("Attended Nursery", ["yes", "no"])
        higher = st.selectbox("Wants Higher Education", ["yes", "no"])
        internet = st.selectbox("Internet Access", ["yes", "no"])
        romantic = st.selectbox("Romantic Relationship", ["yes", "no"])

    st.header("3. Lifestyle Information")

    col1, col2 = st.columns(2)

    with col1:
        famrel = st.selectbox("Family Relationship Quality", [1, 2, 3, 4, 5])
        freetime = st.selectbox("Free Time", [1, 2, 3, 4, 5])
        goout = st.selectbox("Going Out with Friends", [1, 2, 3, 4, 5])

    with col2:
        Dalc = st.selectbox("Workday Alcohol Consumption", [1, 2, 3, 4, 5])
        Walc = st.selectbox("Weekend Alcohol Consumption", [1, 2, 3, 4, 5])
        health = st.selectbox("Health Status", [1, 2, 3, 4, 5])
        absences = st.number_input(
            "Number of Absences",
            min_value=0,
            max_value=100,
            value=0
        )

    st.write("---")

    submit_button = st.form_submit_button(
        "🔍 Predict Student Performance",
        use_container_width=True
    )

# -----------------------------------
# PREDICTION
# -----------------------------------

if submit_button:

    student = {
        "school": school,
        "sex": sex,
        "age": age,
        "address": address,
        "famsize": famsize,
        "Pstatus": Pstatus,
        "Medu": Medu,
        "Fedu": Fedu,
        "Mjob": Mjob,
        "Fjob": Fjob,
        "reason": reason,
        "guardian": guardian,
        "traveltime": traveltime,
        "studytime": studytime,
        "failures": failures,
        "schoolsup": schoolsup,
        "famsup": famsup,
        "paid": paid,
        "activities": activities,
        "nursery": nursery,
        "higher": higher,
        "internet": internet,
        "romantic": romantic,
        "famrel": famrel,
        "freetime": freetime,
        "goout": goout,
        "Dalc": Dalc,
        "Walc": Walc,
        "health": health,
        "absences": absences
    }

    # Convert input into a DataFrame
    input_data = pd.DataFrame([student])

    try:
        if not model_path.exists():
            st.error(
                "Model file not found. Please run py main.py "
                "to train and save the model first."
            )
        else:
            # Load saved machine learning model
            model = joblib.load(model_path)

            # Make prediction
            prediction = model.predict(input_data)[0]

            st.write("---")
            st.header("4. Prediction Result")

            if prediction == 1:
                st.success("🎉 Student Result: PASS")
                st.balloons()
            else:
                st.error("Student Result: FAIL")

            st.info(
                "This prediction is based on the trained "
                "machine learning model. It is an estimate, "
                "not a guarantee of the student's actual result."
            )

    except Exception as e:
        st.error(f"An error occurred: {e}")
