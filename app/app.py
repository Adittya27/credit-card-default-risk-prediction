import sys
import os
import pandas as pd
import streamlit as st

sys.path.insert(0, ".")

from src.predict import predict
from src.logger import log_prediction
from src.monitoring import detect_drift


# Page Configuration
st.set_page_config(
    page_title="Credit Card MLOps Platform",
    page_icon="💳",
    layout="wide"
)


# Sidebar
with st.sidebar:

    st.title("💳 MLOps Platform")
    st.caption("Credit Card Default Risk Prediction")

    st.subheader("🏆 Active Model")

    st.info("Model: Gradient Boosting")

    col1, col2 = st.columns(2)

    col1.metric("Val Accuracy", "82.22%")
    col2.metric("Val ROC-AUC", "78.79%")

    col1, col2 = st.columns(2)

    col1.metric("Val Avg. Precision", "56.72%")
    col2.metric("Features", "15")

    model_size = os.path.getsize("models/model.pkl") / (1024 ** 2)

    st.metric("Model Size", f"{model_size:.2f} MB")

    with st.expander("Selection Rationale"):

        st.write(
            "Gradient Boosting was selected based on its "
            "cross-validation Average Precision score."
        )

        st.write(
            "Feature selection reduced the number of "
            "features from 34 to 15."
        )

        st.write(
            "Hyperparameters were optimized using Optuna."
        )

    st.divider()

    st.subheader("📡 Live Monitoring")

    prediction_count = 0

    if os.path.exists("logs/predictions.csv"):
        prediction_count = len(
            pd.read_csv("logs/predictions.csv")
        )

    st.metric("Logged Inferences", prediction_count)

    st.divider()

    st.caption("Educational Machine Learning Project")


# Navigation Tabs
tab1, tab2, tab3 = st.tabs([
    "💳 Live Inference",
    "📊 Model Lineage & Metrics",
    "🛡️ Data Drift & Monitoring"
])


# TAB 1 - LIVE INFERENCE
with tab1:

    st.header("Credit Card Default Risk Prediction")

    st.write(
        "Provide customer financial details to estimate "
        "the probability of credit card default."
    )

    st.info("Use synthetic customer details for this demonstration.")

    st.subheader("Customer Information")

    col1, col2 = st.columns(2)

    with col1:
        limit_bal = st.number_input(
            "Credit Limit",
            min_value=1,
            value=100000,
            step=10000
        )

    with col2:
        age = st.slider(
            "Age",
            min_value=18,
            max_value=100,
            value=30
        )

    customer_data = {
        "limit_bal": limit_bal,
        "age": age
    }

    # Repayment History
    st.subheader("Repayment History")

    pay_status_cols = [
        "pay_0", "pay_2", "pay_3",
        "pay_4", "pay_5", "pay_6"
    ]

    cols = st.columns(3)

    for i in range(6):

        with cols[i % 3]:

            customer_data[pay_status_cols[i]] = st.slider(
                f"Month {i + 1}",
                min_value=-2,
                max_value=8,
                value=0,
                key=f"status_{i}"
            )

    # Bill Amounts
    st.subheader("Bill Amounts")

    cols = st.columns(3)

    for i in range(1, 7):

        with cols[(i - 1) % 3]:

            customer_data[f"bill_amt{i}"] = st.number_input(
                f"Month {i}",
                value=0,
                step=1000,
                key=f"bill_{i}"
            )

    # Payment Amounts
    st.subheader("Payment Amounts")

    cols = st.columns(3)

    for i in range(1, 7):

        with cols[(i - 1) % 3]:

            customer_data[f"pay_amt{i}"] = st.number_input(
                f"Month {i}",
                min_value=0,
                value=0,
                step=1000,
                key=f"payment_{i}"
            )

    # Prediction
    if st.button("Predict Default Risk", type="primary"):

        input_data = pd.DataFrame([customer_data])

        prediction, probability = predict(input_data)

        log_prediction(input_data, prediction, probability)

        st.session_state["prediction"] = int(prediction[0])
        st.session_state["probability"] = float(probability[0])
        st.session_state["customer_data"] = customer_data.copy()

        st.rerun()

    # Prediction Results
    if "prediction" in st.session_state:

        st.divider()

        st.subheader("Prediction Results")

        if st.session_state["customer_data"] != customer_data:
            st.info("Inputs changed. Click Predict Default Risk to update the result.")

        else:

            col1, col2 = st.columns(2)

            with col1:

                if st.session_state["prediction"] == 1:
                    st.error("Predicted Status: Default")
                else:
                    st.success("Predicted Status: Non-Default")

            with col2:

                st.metric(
                    "Estimated Default Probability",
                    f"{st.session_state['probability'] * 100:.2f}%"
                )

            st.progress(st.session_state["probability"])

    st.caption(
        "Educational project. Not intended for real lending decisions."
    )


# TAB 2 - MODEL LINEAGE AND METRICS
with tab2:

    st.header("Model Lineage & Performance Metrics")

    st.write(
        "Comparison of baseline models, optimized models "
        "and final model evaluation results."
    )

    reports = {
        "Baseline Model Comparison":
            "reports/model_comparison.csv",

        "Hyperparameter Optimization Comparison":
            "reports/optimization_comparison.csv",

        "Feature Selection Comparison":
            "reports/feature_selection_comparison.csv",

        "Final Model Evaluation":
            "reports/final_model_evaluation.csv",

        "Validation vs Test Performance":
            "reports/validation_test_comparison.csv",

        "Feature Importance":
            "reports/feature_importance.csv"
    }

    for title, file_path in reports.items():

        st.subheader(title)

        if os.path.exists(file_path):

            report = pd.read_csv(file_path)

            st.dataframe(
                report.round(4),
                hide_index=True
            )

        else:

            st.info("Report unavailable.")

        st.divider()


# TAB 3 - DATA DRIFT AND MONITORING
with tab3:

    st.header("Production Data Drift & Quality Monitoring")

    st.write(
        "Monitoring production inputs against the reference "
        "training dataset using the Kolmogorov-Smirnov "
        "(KS) two-sample test."
    )

    # Drift Check
    if st.button("Run Drift Check", type="primary"):

        st.session_state.pop("drift_report", None)

        if not os.path.exists("logs/predictions.csv"):

            st.info(
                "No production inferences logged yet. "
                "Submit predictions using the Live Inference tab."
            )

        elif not os.path.exists("models/reference_data.csv"):

            st.warning(
                "Reference training dataset unavailable."
            )

        else:

            report = detect_drift()

            st.session_state["drift_report"] = report
            st.session_state["drift_prediction_count"] = prediction_count

    # Drift Results
    if "drift_report" in st.session_state:

        report = st.session_state["drift_report"]

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Analyzed Inferences",
            st.session_state["drift_prediction_count"]
        )

        col2.metric(
            "Monitored Features",
            len(report)
        )

        col3.metric(
            "Drifted Features",
            int(report["drift_detected"].sum())
        )

        st.dataframe(
            report.round(4),
            hide_index=True
        )

        if report["drift_detected"].any():

            st.warning("Potential data drift detected.")

        else:

            st.success(
                "No statistically significant data drift detected."
            )

        st.caption(
            "Reliable drift detection requires sufficient "
            "production samples."
        )