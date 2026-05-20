
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# Load model and scaler
model = joblib.load("diabetes_model.pkl")
scaler = joblib.load("scaler.pkl")

st.title("Diabetes Prediction Dashboard(የስኳር በሽታ ትንበያ ዳሽቦርድ)")
st.write("Enter patient data or upload a CSV file to predict diabetes.")

# --- Single patient input ---
st.subheader("Single Patient Prediction(የታካሚዉ መርጃ ያስገቡ)")
preg = st.number_input("Pregnancies or እርግዝና", min_value=0, max_value=20)
glucose = st.number_input("Glucose Level(የግሉኮስ ደረጃ)", min_value=0, max_value=250)
bp = st.number_input("Blood Pressure(የደም ግፊት)", min_value=0, max_value=150)
skin = st.number_input("Skin Thickness", min_value=0, max_value=100)
insulin = st.number_input("Insulin Level", min_value=0, max_value=900)
bmi = st.number_input("BMI", min_value=0.0, max_value=70.0)
dpf = st.number_input("Diabetes Pedigree Function(የስኳር በሽታ የዘር ውርስ)", min_value=0.0, max_value=3.0)
age = st.number_input("Age", min_value=1, max_value=120)

if st.button("Predict Single Patient or የ ኣንድ ታካሚን ትነብያየ "):
    input_data = np.array([[preg, glucose, bp, skin, insulin, bmi, dpf, age]])
    scaled_data = scaler.transform(input_data)
    prediction = model.predict(scaled_data)[0]
    result = "Diabetic" if prediction == 1 else "Not Diabetic"
    if prediction == 1:
        st.error(f" Prediction: {result}")
    else:
        st.success(f" Prediction: {result}")

st.markdown("---")

# --- CSV batch upload ---
st.subheader("Batch Prediction via CSV or የ ብዙ ሰው መርጃ ያስገቡ ወይም ፋይል ይሰቀሉ")
uploaded_file = st.file_uploader("ከስኳር በሽታ ባህሪያት ጋር CSV ይስቀሉ (Upload CSV with diabetes features)", type="csv")
if uploaded_file:
    df = pd.read_csv(uploaded_file)
    expected_cols = ['Pregnancies','Glucose','BloodPressure','SkinThickness','Insulin','BMI','DiabetesPedigreeFunction','Age']
    if not all(col in df.columns for col in expected_cols):
        st.error(f"CSV must contain columns: {', '.join(expected_cols)}")
    else:
        scaled_features = scaler.transform(df[expected_cols])
        df['Prediction'] = model.predict(scaled_features)
        df['Result'] = df['Prediction'].apply(lambda x: "Diabetic" if x==1 else "Not Diabetic")

        st.subheader("Prediction Distribution")
        fig, ax = plt.subplots()
        sns.countplot(x='Result', data=df, ax=ax, palette="Set2")
        st.pyplot(fig)

        st.subheader("Predictions Table")
        st.dataframe(df)

        csv = df.to_csv(index=False)
        st.download_button("Download Predictions CSV", data=csv, file_name="diabetes_predictions.csv")