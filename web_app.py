# Simple Streamlit prediction page
import streamlit as st
from predict import predict_student

st.set_page_config(page_title="Student Performance", page_icon="📚")
st.title("Student Performance Prediction")
st.write("Enter the student's information to predict Low, Medium or High performance.")

with st.form("prediction"):
    age = st.number_input("Age", 15, 60, 20)
    attendance_pct = st.slider("Attendance (%)", 0.0, 100.0, 75.0)
    study_hours_per_week = st.number_input("Study hours per week", 0.0, 100.0, 12.0)
    previous_score = st.slider("Previous score", 0.0, 100.0, 65.0)
    assignment_completion_pct = st.slider("Assignments completed (%)", 0.0, 100.0, 75.0)
    internal_assessment_score = st.slider("Internal assessment score", 0.0, 100.0, 65.0)
    participation_score = st.slider("Participation (0-10)", 0.0, 10.0, 6.0)
    sleep_hours_per_day = st.number_input("Sleep hours per day", 0.0, 24.0, 7.0)
    extracurricular_hours_per_week = st.number_input("Extracurricular hours per week", 0.0, 100.0, 4.0)
    failed_subjects = st.number_input("Failed subjects", 0, 20, 0)
    submit = st.form_submit_button("Predict")

if submit:
    student = dict(
        age=age, attendance_pct=attendance_pct,
        study_hours_per_week=study_hours_per_week, previous_score=previous_score,
        assignment_completion_pct=assignment_completion_pct,
        internal_assessment_score=internal_assessment_score,
        participation_score=participation_score, sleep_hours_per_day=sleep_hours_per_day,
        extracurricular_hours_per_week=extracurricular_hours_per_week,
        failed_subjects=failed_subjects
    )
    try:
        answer = predict_student(student)
        st.success("Predicted performance: " + answer["performance"])
        st.write("Model probability:", f'{answer["confidence"] * 100:.1f}%')
        st.write("Probabilities for each category:")
        st.bar_chart(answer["probabilities"])
    except (ValueError, FileNotFoundError) as error:
        st.error(str(error))
