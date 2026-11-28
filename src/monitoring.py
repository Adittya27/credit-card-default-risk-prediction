import pandas as pd
from scipy.stats import ks_2samp
from src.preprocessing import preprocess_data


def detect_drift():

    reference_data = pd.read_csv("data/processed/train.csv")
    production_data = pd.read_csv("logs/predictions.csv")

    reference_data = preprocess_data(reference_data)
    production_data = preprocess_data(production_data)

    drift_results = []

    for feature in reference_data.columns:

        statistic, p_value = ks_2samp(
            reference_data[feature],
            production_data[feature]
        )

        drift_results.append({
            "feature": feature,
            "ks_statistic": statistic,
            "p_value": p_value,
            "drift_detected": p_value < 0.05
        })

    drift_report = pd.DataFrame(drift_results)

    drift_report.to_csv("reports/data_drift_report.csv", index=False)

    return drift_report


if __name__ == "__main__":

    report = detect_drift()

    print(report.round(4).to_string(index=False))

    print("\nTotal Features:", len(report))
    print("Drifted Features:", report["drift_detected"].sum())