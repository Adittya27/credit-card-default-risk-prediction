import pandas as pd
import numpy as np
import joblib

pay_status_cols = [
    "pay_0", "pay_2", "pay_3",
    "pay_4", "pay_5", "pay_6"
]

bill_amt_cols = [f"bill_amt{i}" for i in range(1, 7)]

pay_amt_cols = [f"pay_amt{i}" for i in range(1, 7)]

def feature_engineering(data):

    data = data.copy()

    data["avg_bill_amt"] = data[bill_amt_cols].mean(axis=1)
    data["max_bill_amt"] = data[bill_amt_cols].max(axis=1)

    data["avg_pay_amt"] = data[pay_amt_cols].mean(axis=1)
    data["max_pay_amt"] = data[pay_amt_cols].max(axis=1)

    data["avg_credit_utilization"] = data["avg_bill_amt"] / data["limit_bal"]

    data["current_credit_utilization"] = data["bill_amt1"] / data["limit_bal"]

    data["max_pay_delay"] = data[pay_status_cols].max(axis=1).clip(lower=0)

    data["delayed_months"] = (data[pay_status_cols] > 0).sum(axis=1)

    data["zero_payment_months"] = (data[pay_amt_cols] == 0).sum(axis=1)

    data["bill_trend"] = data["bill_amt1"] - data["bill_amt6"]

    data["payment_trend"] = data["pay_amt1"] - data["pay_amt6"]

    return data

def preprocess_data(data):

    data = data.copy()

    data.columns = data.columns.str.strip().str.lower()

    data = feature_engineering(data)

    selected_features = joblib.load("models/selected_features.pkl")

    data = data[selected_features]

    return data