import streamlit as st
import pandas as pd
import joblib
import time

# ===============================
# PAGE CONFIG
# ===============================

st.set_page_config(
    page_title="HR Analytics",
    page_icon="📊",
    layout="centered"
)

# ===============================
# LOAD MODEL
# ===============================

@st.cache_resource
def load_model():

    model = joblib.load("hr_model.pkl")

    return model

model = load_model()

# ===============================
# TITLE
# ===============================

st.title("📊 HR Analytics Attrition Prediction")

st.markdown("""
Predict whether an employee is likely to leave the company.
""")

st.divider()

# ===============================
# FORM
# ===============================

with st.form("prediction_form"):

    st.subheader("Employee Information")

    col1, col2 = st.columns(2)

    with col1:

        age = st.number_input(
            "Age",
            min_value=18,
            max_value=60,
            value=30
        )

        business_travel = st.selectbox(
            "Business Travel",
            [
                'Travel_Rarely',
                'Travel_Frequently',
                'Non-Travel'
            ]
        )

        department = st.selectbox(
            "Department",
            [
                'Sales',
                'Research & Development',
                'Human Resources'
            ]
        )

        education_field = st.selectbox(
            "Education Field",
            [
                'Life Sciences',
                'Medical',
                'Marketing',
                'Technical Degree',
                'Human Resources',
                'Other'
            ]
        )

        gender = st.selectbox(
            "Gender",
            [
                'Male',
                'Female'
            ]
        )

        overtime = st.selectbox(
            "OverTime",
            [
                'Yes',
                'No'
            ]
        )

    with col2:

        job_role = st.selectbox(
            "Job Role",
            [
                'Sales Executive',
                'Research Scientist',
                'Laboratory Technician',
                'Manufacturing Director',
                'Healthcare Representative',
                'Manager',
                'Sales Representative',
                'Research Director',
                'Human Resources'
            ]
        )

        monthly_income = st.number_input(
            "Monthly Income",
            min_value=1000,
            max_value=50000,
            value=5000
        )

        total_working_years = st.number_input(
            "Total Working Years",
            min_value=0,
            max_value=40,
            value=5
        )

        years_at_company = st.number_input(
            "Years At Company",
            min_value=0,
            max_value=40,
            value=3
        )

        job_satisfaction = st.slider(
            "Job Satisfaction",
            1,
            4,
            3
        )

        work_life_balance = st.slider(
            "Work Life Balance",
            1,
            4,
            3
        )

    submitted = st.form_submit_button(
        "Predict Attrition"
    )

# ===============================
# PREDICTION
# ===============================

if submitted:

    input_df = pd.DataFrame({
        'Age': [age],
        'BusinessTravel': [business_travel],
        'Department': [department],
        'EducationField': [education_field],
        'Gender': [gender],
        'JobRole': [job_role],
        'MonthlyIncome': [monthly_income],
        'OverTime': [overtime],
        'TotalWorkingYears': [total_working_years],
        'YearsAtCompany': [years_at_company],
        'JobSatisfaction': [job_satisfaction],
        'WorkLifeBalance': [work_life_balance]
    })

    with st.spinner("Analyzing employee data..."):
        time.sleep(2)

    prediction = model.predict(input_df)[0]

    probability = model.predict_proba(input_df)[0]

    st.divider()

    if prediction == 1:

        st.error("⚠️ High Attrition Risk")

        st.write(
            f"Probability of leaving company: {probability[1]*100:.2f}%"
        )

    else:

        st.success("✅ Low Attrition Risk")

        st.write(
            f"Probability of staying in company: {probability[0]*100:.2f}%"
        )