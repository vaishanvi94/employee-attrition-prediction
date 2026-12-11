import streamlit as st
import pandas as pd
import joblib

# Configure page
st.set_page_config(
    page_title="Employee Attrition Predictor",
    page_icon="👨‍💼",
    layout="wide"
)

try:
    # Load trained model pipeline
    model = joblib.load("employee_attrition_model.pkl")

    st.title("👨‍💼 Employee Attrition Prediction App")
    st.write("Enter the employee details below to predict their probability of leaving the company.")

    st.subheader("Employee Information Input Form")

    col1, col2, col3 = st.columns(3)

    with col1:
        age = st.slider("Age", 18, 60, 35)
        gender = st.selectbox("Gender", ["Male", "Female"])
        marital_status = st.selectbox("Marital Status", ["Single", "Married", "Divorced"])
        education = st.selectbox("Education Level", [1, 2, 3, 4, 5], format_func=lambda x: {1: "Below College", 2: "College", 3: "Bachelor", 4: "Master", 5: "Doctor"}[x])
        education_field = st.selectbox("Education Field", ["Life Sciences", "Medical", "Marketing", "Technical Degree", "Other", "Human Resources"])
        distance = st.slider("Distance From Home (miles)", 1, 30, 10)
        num_companies = st.slider("Number of Companies Worked", 0, 9, 2)
        total_working_years = st.slider("Total Working Years", 0, 40, 10)
        training_times = st.slider("Training Times Last Year", 0, 6, 2)
        work_life_balance = st.select_slider("Work Life Balance", options=[1, 2, 3, 4], format_func=lambda x: {1: "Bad", 2: "Good", 3: "Better", 4: "Best"}[x])

    with col2:
        business_travel = st.selectbox("Business Travel", ["Travel_Rarely", "Travel_Frequently", "Non-Travel"])
        department = st.selectbox("Department", ["Research & Development", "Sales", "Human Resources"])
        job_role = st.selectbox("Job Role", ["Sales Executive", "Research Scientist", "Laboratory Technician", "Manufacturing Director", "Healthcare Representative", "Manager", "Sales Representative", "Research Director", "Human Resources"])
        job_level = st.selectbox("Job Level", [1, 2, 3, 4, 5])
        job_involvement = st.select_slider("Job Involvement", options=[1, 2, 3, 4], format_func=lambda x: {1: "Low", 2: "Medium", 3: "High", 4: "Very High"}[x])
        job_satisfaction = st.select_slider("Job Satisfaction", options=[1, 2, 3, 4], format_func=lambda x: {1: "Low", 2: "Medium", 3: "High", 4: "Very High"}[x])
        env_satisfaction = st.select_slider("Environment Satisfaction", options=[1, 2, 3, 4], format_func=lambda x: {1: "Low", 2: "Medium", 3: "High", 4: "Very High"}[x])
        relationship_satisfaction = st.select_slider("Relationship Satisfaction", options=[1, 2, 3, 4], format_func=lambda x: {1: "Low", 2: "Medium", 3: "High", 4: "Very High"}[x])
        overtime = st.selectbox("OverTime Work", ["Yes", "No"])
        stock_option = st.selectbox("Stock Option Level", [0, 1, 2, 3])

    with col3:
        daily_rate = st.number_input("Daily Rate ($)", 100, 1500, 800)
        hourly_rate = st.number_input("Hourly Rate ($)", 30, 100, 65)
        monthly_income = st.number_input("Monthly Income ($)", 1000, 20000, 6500)
        monthly_rate = st.number_input("Monthly Rate ($)", 2000, 27000, 14000)
        percent_salary_hike = st.slider("Percent Salary Hike", 11, 25, 15)
        performance_rating = st.selectbox("Performance Rating", [3, 4], format_func=lambda x: {3: "Excellent", 4: "Outstanding"}[x])
        years_at_company = st.slider("Years At Company", 0, 40, 5)
        years_in_role = st.slider("Years In Current Role", 0, 18, 3)
        years_since_promotion = st.slider("Years Since Last Promotion", 0, 15, 1)
        years_with_manager = st.slider("Years With Current Manager", 0, 17, 3)

    # Package features into a DataFrame with identical names as original data
    input_data = pd.DataFrame({
        'Age': [age],
        'BusinessTravel': [business_travel],
        'DailyRate': [daily_rate],
        'Department': [department],
        'DistanceFromHome': [distance],
        'Education': [education],
        'EducationField': [education_field],
        'EnvironmentSatisfaction': [env_satisfaction],
        'Gender': [gender],
        'HourlyRate': [hourly_rate],
        'JobInvolvement': [job_involvement],
        'JobLevel': [job_level],
        'JobRole': [job_role],
        'JobSatisfaction': [job_satisfaction],
        'MaritalStatus': [marital_status],
        'MonthlyIncome': [monthly_income],
        'MonthlyRate': [monthly_rate],
        'NumCompaniesWorked': [num_companies],
        'OverTime': [overtime],
        'PercentSalaryHike': [percent_salary_hike],
        'PerformanceRating': [performance_rating],
        'RelationshipSatisfaction': [relationship_satisfaction],
        'StockOptionLevel': [stock_option],
        'TotalWorkingYears': [total_working_years],
        'TrainingTimesLastYear': [training_times],
        'WorkLifeBalance': [work_life_balance],
        'YearsAtCompany': [years_at_company],
        'YearsInCurrentRole': [years_in_role],
        'YearsSinceLastPromotion': [years_since_promotion],
        'YearsWithCurrManager': [years_with_manager]
    })

    st.markdown("--- ")

    # Trigger prediction pipeline
    if st.button("Run Attrition Assessment", use_container_width=True):
        # Run prediction
        prediction = model.predict(input_data)[0]
        probability = model.predict_proba(input_data)[0][1]

        st.subheader("Assessment Outcomes:")
        if prediction == 1:
            st.error(f"🚨 High Risk of Attrition! (Probability: {probability * 100:.1f}%)")
            st.markdown("**Recommendation:** Proactively schedule a 1-on-1 meeting. Check indicators such as Job Satisfaction, OverTime, or Work-Life Balance to build a retention strategy.")
        else:
            st.success(f"✅ Low Risk of Attrition. (Probability: {probability * 100:.1f}%)")
            st.markdown("**Recommendation:** Employee's profile is stable. Maintain standard career-growth check-ins and performance management.")

except Exception as e:
    st.error(f"Application Setup Failed: {e}")
