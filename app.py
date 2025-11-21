import streamlit as st
import pandas as pd
import joblib

st.title("Study Break Effectiveness Predictor")

# Load model
try:
    model, feature_columns = joblib.load("model.pkl")
except:
    st.error("❌ model.pkl not found! Run model.py first.")
    st.stop()

# User input interface
study_duration = st.number_input("Study Duration Before Break (minutes)", min_value=10, max_value=300)
break_duration = st.number_input("Break Duration (minutes)", min_value=1, max_value=60)
stress_level = st.slider("Stress Level (1–10)", 1, 10)
focus_before = st.slider("Focus Level Before Break (1–100)", 1, 100)

break_type = st.selectbox("Break Type", ["music", "walk", "phone", "nap", "meditation"])
time_of_day = st.selectbox("Time of Day", ["morning", "afternoon", "evening", "night"])

# Prepare input row
input_dict = {
    "study_duration_before_break": [study_duration],
    "break_duration": [break_duration],
    "stress_level": [stress_level],
    "focus_before": [focus_before],
    "focus_after": [0],
    "break_type": [break_type],
    "time_of_day": [time_of_day]
}

df_user = pd.DataFrame(input_dict)

# Convert categorical features
df_user = pd.get_dummies(df_user)

# Add missing columns
for col in feature_columns:
    if col not in df_user.columns:
        df_user[col] = 0

# Keep column order same as training
df_user = df_user[feature_columns]

if st.button("Predict Effectiveness"):
    prediction = model.predict(df_user)[0]
    st.success(f"✨ Predicted Break Effectiveness: {prediction:.2f} points")
