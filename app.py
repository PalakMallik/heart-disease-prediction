import streamlit as st
# import pickle
import joblib
import pandas as pd

# Load saved files
model = joblib.load("Logistic_regression_heart.pkl")
scaler = joblib.load("scaler.pkl")
columns = joblib.load("columns.pkl")

st.title("🫀 Heart Disease Prediction")
st.markdown("Provide the following details and know if you have heart disease or not.")

age = st.slider("Age ", 18, 100, 30)
sex = st.selectbox("Sex", ["F", "M"])

chest_pain = st.selectbox(
    "Chest Pain Type",
    ["ASY", "ATA", "NAP", "TA"]
)

resting_ecg = st.selectbox(
    "Resting ECG",
    ["LVH", "Normal", "ST"]
)

exercise_angina = st.selectbox(
    "Exercise-Induced Angina",
    ["N", "Y"]
)

st_slope = st.selectbox(
    "ST Slope",
    ["Down", "Flat", "Up"]
)
# sex = st.selectbox("Sex", ["Male", "Female"])
# chest_pain = st.selectbox("Chest pain type", ["ASY", "NAP", "ATA", "TA"])
restingBP = st.number_input("Resting Blood Pressure (in mmHg)", min_value = 50, max_value = 250, value = 120, step = 1)
cholesterol = st.number_input("Cholesterol", 100, 700, 200)
fastingBS = st.selectbox("Fasting Blood Sugar > 120 mg/dL", [0, 1])
# resting_ecg = st.selectbox("Resting ECG", ["Normal", "LVH", "ST"])
maxHR = st.slider("Maximum Heart Rate", 60, 220, 150)
# exercise_angina = st.selectbox("Exercise - Induced Angina", ["Y", "N"])
oldPeak = st.slider("Oldpeak", 0.0, 7.0, 1.0, 0.1)
# st_slope = st.selectbox("ST Slope", ["Flat", "Up", "Down"])

if st.button("Predict"):
    raw_input = {
    "Age": age,
    "RestingBP": restingBP,
    "Cholesterol": cholesterol,
    "FastingBS": fastingBS,
    "MaxHR": maxHR,
    "Oldpeak": oldPeak
    }

    if sex == "M":
        raw_input["Sex_M"] = 1

    if chest_pain != "ASY":
        raw_input[f"ChestPainType_{chest_pain}"] = 1

    if resting_ecg != "LVH":
        raw_input[f"RestingECG_{resting_ecg}"] = 1

    if exercise_angina == "Y":
        raw_input["ExerciseAngina_Y"] = 1

    if st_slope != "Down":
        raw_input[f"ST_Slope_{st_slope}"] = 1

    input_df = pd.DataFrame([raw_input])

    for col in columns:
        if col not in input_df.columns:
            input_df[col] = 0

    input_df = input_df[columns]

    # scale features
    scaled_input = scaler.transform(input_df)

    # predict
    prediction = model.predict(scaled_input)[0]

    probability = model.predict_proba(scaled_input)[0][1]
    st.write(f"**Risk Probability:** {probability*100:.1f}%")

    if prediction == 1:
        st.error(f"❤️‍🩹⚠️ High Risk of Heart Disease\n\nRisk Score: {probability*100: .1f}%")
    else:
        st.success(f"🍀🫶 Low Risk of Heart Disease\n\nRisk Score: {probability*100: .1f}%")