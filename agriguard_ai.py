# ================= IMPORTS =================
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import time
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.pagesizes import A4
from io import BytesIO

# ================= PAGE CONFIG =================
st.set_page_config(page_title="AgriGuard AI Enterprise", layout="wide")

# ================= CUSTOM CSS (Professional UI) =================
st.markdown("""
<style>
.big-font {
    font-size:22px !important;
    font-weight:bold;
}
.stButton>button {
    background-color: #2E8B57;
    color:white;
    border-radius:10px;
}
</style>
""", unsafe_allow_html=True)

# ================= LOGIN =================
def login():
    st.title("🔐 AgriGuard AI Enterprise Login")
    username = st.text_input("Username")
    password = st.text_input("Password", type="password")

    if st.button("Login"):
        if username == "admin" and password == "1234":
            st.session_state.logged_in = True
        else:
            st.error("Invalid Credentials")

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if not st.session_state.logged_in:
    login()
    st.stop()

# ================= LOAD DATA =================
data = pd.read_csv("voc_600_dataset.csv")

X = data[['VOC', 'Temperature', 'Humidity', 'SoilMoisture', 'LightIntensity']]
y = data['Disease']

# ================= ADVANCED MODEL =================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    random_state=42
)

model.fit(X_train, y_train)
accuracy = model.score(X_test, y_test)

# ================= SIDEBAR =================
st.sidebar.header("📊 Enterprise Analytics")
st.sidebar.success(f"Model Accuracy: {accuracy*100:.2f}%")

crop_type = st.sidebar.selectbox(
    "Select Crop Type",
    ["Tomato", "Potato", "Wheat", "Rice", "Maize",
     "Cotton", "Sugarcane", "Chili", "Brinjal",
     "Groundnut", "Banana", "Mango"]
)

# ================= TABS =================
tab1, tab2, tab3, tab4 = st.tabs(
    ["Prediction", "Live Monitoring", "Analytics", "AI Assistant"]
)

# ================= TAB 1 - PREDICTION =================
with tab1:
    st.subheader("🌿 Smart Disease Prediction")

    voc = st.number_input("VOC Level")
    temp = st.number_input("Temperature")
    humidity = st.number_input("Humidity")
    soil = st.number_input("Soil Moisture")
    light = st.number_input("Light Intensity")

    if st.button("Predict Disease"):

        input_data = np.array([[voc, temp, humidity, soil, light]])
        prediction = model.predict(input_data)[0]
        probability = model.predict_proba(input_data)
        confidence = np.max(probability) * 100

        st.success(f"Predicted Disease: {prediction}")
        st.info(f"Confidence Level: {confidence:.2f}%")

        # ========== PDF REPORT ==========
        buffer = BytesIO()
        doc = SimpleDocTemplate(buffer, pagesize=A4)
        styles = getSampleStyleSheet()
        elements = []

        elements.append(Paragraph("AgriGuard AI - Disease Report", styles['Title']))
        elements.append(Spacer(1, 12))
        elements.append(Paragraph(f"Crop: {crop_type}", styles['Normal']))
        elements.append(Paragraph(f"Prediction: {prediction}", styles['Normal']))
        elements.append(Paragraph(f"Confidence: {confidence:.2f}%", styles['Normal']))

        doc.build(elements)
        buffer.seek(0)

        st.download_button(
            label="📄 Download PDF Report",
            data=buffer,
            file_name="AgriGuard_Report.pdf",
            mime="application/pdf"
        )

# ================= TAB 2 - LIVE MONITORING =================
with tab2:
    st.subheader("📡 Real-Time Sensor Monitoring")

    chart = st.line_chart(pd.DataFrame({
        "VOC": [],
        "Temperature": []
    }))

    for i in range(20):
        new_data = pd.DataFrame({
            "VOC": [np.random.randint(200, 800)],
            "Temperature": [np.random.randint(20, 40)]
        })
        chart.add_rows(new_data)
        time.sleep(0.3)

# ================= TAB 3 - ANALYTICS =================
with tab3:
    st.subheader("📊 Model Performance Analytics")

    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)

    fig, ax = plt.subplots()
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(ax=ax)
    st.pyplot(fig)

    st.subheader("🌟 Feature Importance")

    feature_importance = pd.Series(
        model.feature_importances_,
        index=X.columns
    ).sort_values(ascending=False)

    fig2, ax2 = plt.subplots()
    feature_importance.plot(kind="bar", ax=ax2)
    st.pyplot(fig2)

# ================= TAB 4 - AI ASSISTANT =================
with tab4:
    st.subheader("🤖 AI Crop Assistant")

    user_input = st.text_input("Ask about crop disease treatment:")

    treatments = {
        "blight": "Apply copper fungicide and remove infected leaves.",
        "powdery mildew": "Use sulfur spray and improve airflow.",
        "rust": "Apply neem oil weekly and remove infected parts.",
        "leaf spot": "Use broad-spectrum fungicide.",
        "root rot": "Improve soil drainage and avoid overwatering."
    }

    if user_input:
        query = user_input.lower()
        found = False

        for disease in treatments:
            if disease in query:
                st.success(f"🩺 Treatment for {disease.title()}:\n\n{treatments[disease]}")
                found = True
                break

        if not found:
            st.info("🌿 Maintain balanced environmental conditions.")