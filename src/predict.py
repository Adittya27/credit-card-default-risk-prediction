import pandas as pd
import joblib
from src.preprocessing import preprocess_data


def predict(data):

    model = joblib.load("models/model.pkl")

    processed_data = preprocess_data(data)

    prediction = model.predict(processed_data)

    probability = model.predict_proba(processed_data)[:, 1]

    return prediction, probability


if __name__ == "__main__":

    data = pd.read_csv("data/processed/test.csv").drop(columns=["default"]).head(5)

    prediction, probability = predict(data)

    print("Predictions:", prediction)
    print("Default Probabilities:", probability)