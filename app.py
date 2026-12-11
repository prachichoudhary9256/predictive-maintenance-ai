
import streamlit as st
import pandas as pd
import joblib

# Page Configuration
st.set_page_config(
    page_title="Predictive Maintenance AI",
    page_icon="⚙️",
    layout="wide"
)

# Session State
if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

if "latest_prediction" not in st.session_state:
    st.session_state.latest_prediction = None

# Dark Theme Styling
st.markdown("""
<style>
.stApp {
    background: #0B1120;
    color: #E2E8F0;
}
[data-testid="stSidebar"] {
    background: #111827;
}
.block-container {
    padding-top: 2rem;
}
h1, h2, h3 {
    color: #F1F5F9;
}
[data-testid="stMetric"] {
    background: #172235;
    border: 1px solid #26364D;
    padding: 18px;
    border-radius: 12px;
}
.stButton > button {
    background: #06B6D4;
    color: #07111F;
    border-radius: 8px;
    border: none;
    font-weight: bold;
    width: 100%;
}
.stButton > button:hover {
    background: #22D3EE;
    color: #07111F;
}
[data-testid="stProgressBar"] > div > div {
    background-color: #06B6D4;
}
</style>
""", unsafe_allow_html=True)

# Load Model and Metrics
model = joblib.load("maintenance_model.pkl")
model_metrics = joblib.load("model_metrics.pkl")

# Header
st.title("⚙️ PREDICTIVE MAINTENANCE AI")
st.caption("INTELLIGENT EQUIPMENT CONDITION MONITORING")
st.divider()

# Sidebar
st.sidebar.title("⚙️ CONTROL PANEL")
st.sidebar.caption("Equipment input parameters")

temperature = st.sidebar.slider(
    "Temperature (°C)", 40, 110, 75
)

vibration = st.sidebar.slider(
    "Vibration", 0.1, 7.0, 3.0
)

pressure = st.sidebar.slider(
    "Pressure", 20, 100, 60
)

machine_age = st.sidebar.slider(
    "Machine Age (Years)", 1, 20, 10
)

# Equipment Overview
st.subheader("📊 Equipment Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Temperature", f"{temperature} °C")
col2.metric("Vibration", vibration)
col3.metric("Pressure", pressure)
col4.metric("Machine Age", f"{machine_age} Years")

st.divider()

# AI Prediction Center
st.subheader("🤖 AI Prediction Center")

if st.button("ANALYSE EQUIPMENT CONDITION"):

    machine = pd.DataFrame([{
        "temperature": temperature,
        "vibration": vibration,
        "pressure": pressure,
        "machine_age": machine_age
    }])

    result = model.predict(machine)[0]
    probability = model.predict_proba(machine)[0][1]

    prediction_probabilities = model.predict_proba(machine)[0]
    confidence = max(prediction_probabilities) * 100

    # Risk Classification
    if probability < 0.30:
        status = "LOW RISK"
    elif probability < 0.70:
        status = "MEDIUM RISK"
    else:
        status = "HIGH RISK"

    # Equipment Health Score
    health_score = 100 - (probability * 100)

    # Save Latest Prediction
    st.session_state.latest_prediction = {
        "status": status,
        "probability": probability,
        "confidence": confidence,
        "health_score": health_score
    }

    # Save Prediction History
    st.session_state.prediction_history.append({
        "Temperature": temperature,
        "Vibration": vibration,
        "Pressure": pressure,
        "Machine Age": machine_age,
        "Date & Time": pd.Timestamp.now().strftime(
            "%d-%m-%Y %H:%M:%S"
        ),
        "Failure Risk": round(probability * 100, 2),
        "Status": status
    })

# Prediction Results
if st.session_state.latest_prediction is not None:

    prediction = st.session_state.latest_prediction

    st.subheader("Prediction Results")
    st.markdown("### 🚦 MACHINE RISK LEVEL")

    if prediction["status"] == "LOW RISK":
        st.success(
            "🟢 LOW RISK — Equipment condition is good"
        )
    elif prediction["status"] == "MEDIUM RISK":
        st.warning(
            "🟡 MEDIUM RISK — Maintenance attention recommended"
        )
    else:
        st.error(
            "🔴 HIGH RISK — Maintenance inspection recommended"
        )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Estimated Failure Risk",
        f"{prediction['probability'] * 100:.2f}%"
    )

    col2.metric(
        "❤️ Equipment Health Score",
        f"{prediction['health_score']:.2f}/100"
    )

    col3.metric(
        "🎯 Prediction Confidence",
        f"{prediction['confidence']:.2f}%"
    )

    # Equipment Health Indicator
    st.subheader("🎯 Equipment Health Indicator")

    st.write("Machine Health")
    st.progress(int(prediction["health_score"]))

    st.write("Estimated Failure Risk")
    st.progress(float(prediction["probability"]))

    st.caption(
        "Prediction generated using a synthetic-data-trained "
        "Random Forest demonstration model."
    )

st.divider()

# Machine Sensor Analytics
st.subheader("📊 Machine Sensor Analytics")

sensor_data = pd.DataFrame({
    "Sensor": ["Temperature", "Vibration", "Pressure"],
    "Reading": [temperature, vibration, pressure]
})

st.bar_chart(sensor_data.set_index("Sensor"))

# Machine Status Dashboard
st.subheader("⚙️ Machine Status Dashboard")

col1, col2 = st.columns(2)

col1.metric(
    "Current Machine Temperature",
    f"{temperature} °C"
)

col2.metric(
    "Current Machine Vibration",
    vibration
)

col3, col4 = st.columns(2)

col3.metric(
    "Current Machine Pressure",
    pressure
)

col4.metric(
    "Machine Age",
    f"{machine_age} Years"
)

st.divider()

# AI Model Performance
st.subheader("🧠 AI Model Performance")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Accuracy",
    f"{model_metrics['accuracy'] * 100:.2f}%"
)

col2.metric(
    "Precision",
    f"{model_metrics['precision'] * 100:.2f}%"
)

col3.metric(
    "Recall",
    f"{model_metrics['recall'] * 100:.2f}%"
)

col4.metric(
    "F1 Score",
    f"{model_metrics['f1_score'] * 100:.2f}%"
)

st.caption(
    "Performance measured on the held-out test dataset."
)

# Confusion Matrix
st.subheader("📋 Confusion Matrix")

cm = model_metrics["confusion_matrix"]

cm_df = pd.DataFrame(
    cm,
    index=["Actual: No Failure", "Actual: Failure"],
    columns=["Predicted: No Failure", "Predicted: Failure"]
)

st.dataframe(cm_df, use_container_width=True)

# Feature Importance Analysis
st.subheader("🔍 Feature Importance Analysis")

importance_data = pd.DataFrame({
    "Feature": list(
        model_metrics["feature_importance"].keys()
    ),
    "Importance": list(
        model_metrics["feature_importance"].values()
    )
})

importance_data = importance_data.sort_values(
    by="Importance",
    ascending=False
)

st.bar_chart(
    importance_data.set_index("Feature")
)
# System Status Dashboard
st.subheader("🖥️ System Status")

col1, col2, col3 = st.columns(3)

col1.metric("AI Model", "ACTIVE")
col2.metric("Dataset", "LOADED")
col3.metric("System", "OPERATIONAL")
# Model Information
st.subheader("🤖 Model Information")

col1, col2, col3 = st.columns(3)

col1.metric("Algorithm", "Random Forest")
col2.metric("Training Samples", "800")
col3.metric("Testing Samples", "200")

st.info(
    "The model is trained on 1,000 synthetic machine sensor "
    "records using a Random Forest Classifier."
)

st.divider()

# Prediction History
st.subheader("🟣 Prediction History")

if st.session_state.prediction_history:

    history_df = pd.DataFrame(
        st.session_state.prediction_history
    )

    st.dataframe(
        history_df,
        use_container_width=True
    )

    # Failure Risk Trend
    st.subheader("📈 Failure Risk Trend")

    st.line_chart(history_df["Failure Risk"])

    # Download Prediction History
    csv = history_df.to_csv(index=False)

    st.download_button(
        label="📥 Download Prediction History",
        data=csv,
        file_name="prediction_history.csv",
        mime="text/csv"
    )

    # Maintenance Report
    latest = history_df.iloc[-1]

    report = f"""
PREDICTIVE MAINTENANCE AI REPORT

Date: {pd.Timestamp.now().strftime("%d-%m-%Y")}
Time: {pd.Timestamp.now().strftime("%H:%M:%S")}

Total Predictions: {len(history_df)}

Latest Equipment Readings:
Temperature: {latest['Temperature']} °C
Vibration: {latest['Vibration']}
Pressure: {latest['Pressure']}
Machine Age: {latest['Machine Age']} years

Failure Risk: {latest['Failure Risk']}%
Status: {latest['Status']}
"""

    st.download_button(
        label="📄 Download Maintenance Report",
        data=report,
        file_name="maintenance_report.txt",
        mime="text/plain"
    )

    # Clear Prediction History
    if st.button("🗑️ Clear Prediction History"):
        st.session_state.prediction_history = []
        st.session_state.latest_prediction = None
        st.rerun()

else:
    st.info(
        "No predictions recorded yet. Analyse equipment to begin."
    )

# Prediction Summary
st.subheader("📈 Prediction Summary")

total = len(st.session_state.prediction_history)

high_risk = sum(
    1 for item in st.session_state.prediction_history
    if item["Status"] == "HIGH RISK"
)

medium_risk = sum(
    1 for item in st.session_state.prediction_history
    if item["Status"] == "MEDIUM RISK"
)

low_risk = sum(
    1 for item in st.session_state.prediction_history
    if item["Status"] == "LOW RISK"
)

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Predictions", total)
col2.metric("High Risk", high_risk)
col3.metric("Medium Risk", medium_risk)
col4.metric("Low Risk", low_risk)

# Machine Risk Distribution
st.subheader("📊 Machine Risk Distribution")

risk_data = pd.DataFrame({
    "Risk Level": ["High Risk", "Medium Risk", "Low Risk"],
    "Number of Predictions": [
        high_risk,
        medium_risk,
        low_risk
    ]
})

st.bar_chart(
    risk_data.set_index("Risk Level")
)
# Project Overview
st.subheader("📖 About This Project")

st.write("""
Predictive Maintenance AI is a machine learning-based application
designed to estimate the failure risk of industrial equipment.

It analyses four machine parameters:
- Temperature
- Vibration
- Pressure
- Machine Age

Using a Random Forest Classifier, it predicts equipment failure
risk and displays machine health indicators.

The application also provides prediction history, sensor analytics,
model evaluation, and downloadable maintenance reports.
""")

st.subheader("⚙️ How It Works")

st.markdown("""
1. Enter machine sensor readings.
2. The AI model analyses the input.
3. The system estimates failure probability.
4. Equipment risk and health scores are displayed.
5. Predictions are saved in the history.
""")
# Footer
st.divider()

st.markdown("""
<div style="text-align:center; padding:15px;">
    <h3>⚙️ PREDICTIVE MAINTENANCE AI</h3>
    <p>Machine Learning | Artificial Intelligence | Predictive Analytics</p>
    <p>Developed for Hackathon 2026</p>
    <p>Built with Python, Streamlit and Scikit-learn</p>
</div>
""", unsafe_allow_html=True)