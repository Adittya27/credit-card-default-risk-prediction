import sys
import pandas as pd
import streamlit as st
import os
from src.monitoring import detect_drift

sys.path.insert(0, ".")

from src.predict import predict
from src.logger import log_prediction


st.set_page_config(
    page_title="Credit Card Default Risk Prediction",
    page_icon="💳",
    layout="wide"
)

st.title("Credit Card Default Risk Prediction System")

st.write("Enter customer details to predict the risk of credit card default.")

st.subheader("Customer Information")

col1, col2 = st.columns(2)

with col1:
    limit_bal = st.number_input(
        "Credit Limit",
        min_value=1,
        value=100000
    )

with col2:
    age = st.number_input(
        "Age",
        min_value=18,
        max_value=100,
        value=30
    )

st.subheader("Repayment History")

pay_status_cols = ["pay_0", "pay_2", "pay_3", "pay_4", "pay_5", "pay_6"]

customer_data = {
    "limit_bal": limit_bal,
    "age": age
}

for i in range(6):
    customer_data[pay_status_cols[i]] = st.number_input(
        f"Repayment Status - Month {i + 1}",
        min_value=-2,
        max_value=8,
        value=0
    )

st.subheader("Bill Amounts")

for i in range(1, 7):
    customer_data[f"bill_amt{i}"] = st.number_input(
        f"Bill Amount - Month {i}",
        value=0
    )

st.subheader("Payment Amounts")

for i in range(1, 7):
    customer_data[f"pay_amt{i}"] = st.number_input(
        f"Payment Amount - Month {i}",
        min_value=0,
        value=0
    )


if st.button("Predict Default Risk", type="primary"):

    data = pd.DataFrame([customer_data])

    prediction, probability = predict(data)
    log_prediction(data, prediction, probability)


    st.subheader("Prediction Results")

    if prediction[0] == 1:
        st.error("Predicted Status: Default")
    else:
        st.success("Predicted Status: Non-Default")

    st.metric(
        "Estimated Default Probability",
        f"{probability[0] * 100:.2f}%"
    )

st.caption("Educational ML project. Not intended for real lending decisions.")



st.divider()

st.header("Model Monitoring")

if st.button("Check Data Drift"):

    if os.path.exists("logs/predictions.csv"):

        report = detect_drift()

        col1, col2 = st.columns(2)

        col1.metric("Monitored Features", len(report))

        col2.metric(
            "Drifted Features",
            int(report["drift_detected"].sum())
        )

        st.dataframe(report.round(4))

        if report["drift_detected"].any():
            st.warning("Potential data drift detected.")
        else:
            st.success("No statistically significant drift detected.")

        st.caption("Drift results require sufficient production samples.")

    else:
        st.warning("No prediction records available.")