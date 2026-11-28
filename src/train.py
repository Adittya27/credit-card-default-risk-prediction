import pandas as pd
import joblib
import mlflow
import mlflow.sklearn
from sklearn.ensemble import GradientBoostingClassifier
from preprocessing import preprocess_data


def train_model():

    # Load training data
    train_data = pd.read_csv("data/processed/train.csv")

    X_train = train_data.drop(columns=["default"])
    y_train = train_data["default"]

    # Select and prepare features
    X_train = preprocess_data(X_train)

    # Initialize optimized model
    model = GradientBoostingClassifier(
        n_estimators=171,
        learning_rate=0.023200867504756827,
        max_depth=4,
        min_samples_split=8,
        min_samples_leaf=41,
        subsample=0.6298202574719083,
        max_features=0.9934434683002586,
        random_state=42
    )

    # Configure MLflow
    mlflow.set_tracking_uri("http://127.0.0.1:5000")
    mlflow.set_experiment("Credit Card Default Risk Prediction")

    with mlflow.start_run(run_name="Gradient Boosting - Training Script"):

        model.fit(X_train, y_train)

        mlflow.log_params(model.get_params())
        mlflow.log_param("training_samples", X_train.shape[0])
        mlflow.log_param("selected_features", X_train.shape[1])

        mlflow.sklearn.log_model(
            model,
            name="model",
            input_example=X_train.head(5),
            skops_trusted_types=["sklearn.tree._tree.Tree"]
        )

        mlflow.set_tag("sprint", "Sprint 4")

        joblib.dump(model, "models/model.pkl")

    print("Model trained and saved successfully.")


if __name__ == "__main__":
    train_model()