import streamlit as st
import pandas as pd
import numpy as np
import os
from datetime import datetime
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# -------------------------------
# PAGE CONFIG
# -------------------------------
st.set_page_config(page_title="Personalized AI Anemia Monitoring System", page_icon="🩸")
st.title("🩸 Personalized AI Clinical Anemia Monitoring System")

# -------------------------------
# FILE SETUP
# -------------------------------
FILE_NAME = "patient_history.csv"
CLEAN_COLUMNS = ["patient_id","date","hemoglobin","rbc","mcv","mch","mchc","age","gender"]

# Ensure CSV exists
if not os.path.exists(FILE_NAME):
    pd.DataFrame(columns=CLEAN_COLUMNS).to_csv(FILE_NAME, index=False)

# -------------------------------
# SESSION STATE REFRESH
# -------------------------------
if "refresh" not in st.session_state:
    st.session_state.refresh = False

# -------------------------------
# SIDEBAR INPUT
# -------------------------------
st.sidebar.header("Patient Data Input")
input_method = st.sidebar.radio("Select Input Method:", ["Manual Entry", "Upload CSV"])

# Variables
patient_id = None
hb = rbc = mcv = mch = mchc = age = None
gender = None

# -------------------------------
# MANUAL ENTRY
# -------------------------------
if input_method == "Manual Entry":
    patient_id = st.sidebar.text_input("Patient ID")
    hb = st.sidebar.number_input("Hemoglobin (g/dL)", 5.0, 20.0, 12.0)
    rbc = st.sidebar.number_input("RBC", 2.0, 7.0, 4.5)
    mcv = st.sidebar.number_input("MCV", 60.0, 120.0, 90.0)
    mch = st.sidebar.number_input("MCH", 20.0, 40.0, 30.0)
    mchc = st.sidebar.number_input("MCHC", 28.0, 38.0, 34.0)
    age = st.sidebar.number_input("Age", 0, 120, 30)
    gender = st.sidebar.selectbox("Gender", ["M", "F", "Other"])

    save_button = st.sidebar.button("Save CBC Record")
    if save_button and patient_id:
        new_data = pd.DataFrame([{
            "patient_id": patient_id,
            "date": datetime.now(),
            "hemoglobin": hb,
            "rbc": rbc,
            "mcv": mcv,
            "mch": mch,
            "mchc": mchc,
            "age": age,
            "gender": gender
        }])
        new_data.to_csv(FILE_NAME, mode='a', header=False, index=False)
        st.success("✅ CBC Record Saved Successfully!")
        # Trigger rerun
        st.session_state.refresh = not st.session_state.refresh

# -------------------------------
# UPLOAD CSV
# -------------------------------
elif input_method == "Upload CSV":
    uploaded_file = st.sidebar.file_uploader("Upload Multi-Patient CBC CSV", type=["csv"])
    if uploaded_file is not None:
        try:
            new_data = pd.read_csv(uploaded_file)
            new_data.to_csv(FILE_NAME, mode='a', header=False, index=False)
            st.success(f"✅ {len(new_data)} records uploaded successfully!")
            # Trigger rerun
            st.session_state.refresh = not st.session_state.refresh
        except Exception as e:
            st.sidebar.error(f"❌ Error reading CSV: {e}")

# -------------------------------
# LOAD DATABASE
# -------------------------------
data = pd.read_csv(FILE_NAME, usecols=CLEAN_COLUMNS)

if len(data) == 0:
    st.info("No patient records found. Please enter manually or upload CSV.")
else:
    # Patient selection dropdown
    st.sidebar.subheader("Select Patient to Analyze")
    selected_patient = st.sidebar.selectbox("Patient ID", data["patient_id"].unique())

    if selected_patient:
        patient_data = data[data["patient_id"] == selected_patient].sort_values("date")
        hb = patient_data["hemoglobin"].iloc[-1]

        # -------------------------------
        # DISPLAY HISTORY
        # -------------------------------
        st.subheader(f"📋 Patient CBC History: {selected_patient}")
        st.dataframe(patient_data)

        # -------------------------------
        # PERSONALIZED BASELINE
        # -------------------------------
        baseline_hb = patient_data["hemoglobin"].mean()
        baseline_std = patient_data["hemoglobin"].std()
        st.subheader("🧠 Personalized Baseline Analysis")
        st.write(f"Personal Average Hb: {round(baseline_hb,2)} g/dL")
        st.write(f"Natural Variation (Std): {round(baseline_std,2)}")
        if baseline_std > 0 and hb < baseline_hb - 1.5 * baseline_std:
            st.warning("⚠️ Current Hb is below personal baseline!")
        else:
            st.success("✅ Within personal normal range")

        # -------------------------------
        # HEMOGLOBIN TREND & FUTURE PREDICTION
        # -------------------------------
        if len(patient_data) > 2:
            st.subheader("📉 Hemoglobin Trend Analysis")
            patient_data = patient_data.reset_index(drop=True)
            patient_data["visit_index"] = np.arange(len(patient_data))
            X = patient_data[["visit_index"]]
            y = patient_data["hemoglobin"]

            trend_model = LinearRegression()
            trend_model.fit(X, y)
            slope = trend_model.coef_[0]

            # Plot trend
            fig, ax = plt.subplots()
            ax.plot(patient_data["visit_index"], y, marker='o')
            ax.set_xlabel("Visit Number")
            ax.set_ylabel("Hemoglobin")
            st.pyplot(fig)

            st.write(f"Trend Slope: {round(slope,4)}")
            if slope < -0.05:
                st.warning("⚠️ Gradual Decline Detected! Risk of Future Anemia.")
            else:
                st.success("Stable Hemoglobin Trend")

            # Future Hb prediction
            future_visit = np.array([[len(patient_data)]])
            predicted_hb = trend_model.predict(future_visit)[0]
            st.subheader("🔮 Future Hb Prediction")
            st.write(f"Predicted Next Visit Hb: {round(predicted_hb,2)} g/dL")
            if predicted_hb < 11:
                st.error("🚨 High Risk of Developing Anemia Soon!")
            elif predicted_hb < 12:
                st.warning("⚠️ Moderate Future Risk")
            else:
                st.success("Low Future Risk")

        # -------------------------------
        # CURRENT CLASSIFICATION
        # -------------------------------
        st.subheader("🧪 Current Anemia Classification")
        if hb < 8:
            st.error("Severe Anemia")
        elif hb < 11:
            st.warning("Moderate Anemia")
        elif hb < 12:
            st.info("Mild Anemia")
        else:
            st.success("Normal")

        # -------------------------------
        # CLINICAL RECOMMENDATION
        # -------------------------------
        st.subheader("🩺 Clinical Decision Support")
        if hb < 11:
            st.write("- Recommend Iron Profile Test")
            st.write("- Check Vitamin B12 Levels")
            st.write("- Increase Iron-rich diet")
            st.write("- Consult Hematologist")
        else:
            st.write("- Maintain Balanced Diet")
            st.write("- Routine CBC Monitoring")