# 💳 Credit Card Default Risk Prediction System

An end-to-end Machine Learning and MLOps project designed to predict the probability of credit card default using customer financial information, repayment history, historical bill amounts, and payment behavior.

The project implements a complete machine learning lifecycle, including data preprocessing, exploratory data analysis, model training, hyperparameter optimization, feature selection, experiment tracking, model deployment, and data drift monitoring.

---

## 🎯 Project Objectives

- Predict whether a credit card customer is likely to default.
- Identify important factors influencing credit card default risk.
- Compare multiple machine learning algorithms.
- Optimize model performance through hyperparameter tuning.
- Track machine learning experiments using MLflow.
- Implement dataset version control using DVC.
- Develop an interactive prediction dashboard using Streamlit.
- Monitor production data for potential data drift.
- Containerize the application using Docker.

---

## 📊 Dataset

The project uses the Default of Credit Card Clients dataset, containing historical financial and repayment information.

| Attribute | Description |
|---|---|
| Total Records | 30,000 |
| Original Columns | 25 |
| Problem Type | Binary Classification |
| Target Variable | Default |
| Non-Default Customers | 77.88% |
| Default Customers | 22.12% |
| Training Records | 24,000 |
| Testing Records | 6,000 |

### Input Features

- Credit limit
- Customer demographics
- Historical repayment status
- Monthly bill amounts
- Monthly payment amounts

### Target Variable

- `0` — Non-Default
- `1` — Default

---

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Development Environment | VS Code, Jupyter Notebook |
| Data Manipulation | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn, XGBoost, LightGBM |
| Class Imbalance | Imbalanced-learn |
| Hyperparameter Optimization | Optuna |
| Experiment Tracking | MLflow |
| Data Version Control | DVC |
| Model Serialization | Joblib |
| Statistical Monitoring | SciPy |
| User Interface | Streamlit |
| Containerization | Docker |
| Version Control | Git, GitHub |
| Cloud Deployment Platform | Render |

---

## 🏗️ Project Architecture

```text
                  Raw Dataset
                       │
                       ▼
              Data Version Control
                     (DVC)
                       │
                       ▼
              Data Preprocessing
                       │
                       ▼
          Exploratory Data Analysis
                       │
                       ▼
              Feature Engineering
                       │
                       ▼
                Model Training ───────► MLflow
                       │
                       ▼
            Hyperparameter Tuning
                    (Optuna)
                       │
                       ▼
               Feature Selection
                       │
                       ▼
              Final Model Evaluation
                       │
                       ▼
                Model Serialization
                       │
                       ▼
              Streamlit Dashboard
                       │
                       ▼
                Docker Container
                       │
                       ▼
                Cloud Deployment
                       │
                       ▼
           Prediction Logging & Monitoring
```

---

## 📁 Project Structure

```text
credit-card-default-risk-prediction/
│
├── .dvc/
├── .streamlit/
│   └── config.toml
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── processed.dvc
│
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_model_building.ipynb
│   └── 03_model_optimization.ipynb
│
├── src/
│   ├── preprocessing.py
│   ├── train.py
│   ├── predict.py
│   ├── logger.py
│   └── monitoring.py
│
├── models/
│   ├── model.pkl
│   └── selected_features.pkl
│
├── reports/
│   ├── model_comparison.csv
│   ├── shortlisted_models.csv
│   ├── optimization_comparison.csv
│   ├── optimized_model_comparison.csv
│   ├── feature_importance.csv
│   ├── feature_selection_comparison.csv
│   ├── final_model_evaluation.csv
│   ├── validation_test_comparison.csv
│   └── data_drift_report.csv
│
├── app/
│   └── app.py
│
├── logs/
│   └── predictions.csv
│
├── Dockerfile
├── .dockerignore
├── .dvcignore
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 🔄 Project Methodology

The project follows a four-sprint machine learning development methodology.

### Sprint 1 — Data Understanding and Preprocessing

- Dataset loading and inspection
- Data cleaning and missing value analysis
- Duplicate record analysis
- Univariate analysis
- Bivariate analysis
- Multivariate analysis
- Correlation analysis
- Outlier detection
- Stratified train-test splitting
- Feature engineering
- Categorical feature encoding
- Numerical feature scaling
- Dataset version control using DVC

### Sprint 2 — Model Building and Evaluation

- Dummy classifier baseline
- Multiple classification algorithms
- Stratified K-Fold cross-validation
- Class imbalance handling
- Model performance evaluation
- Model comparison and shortlisting
- Experiment tracking using MLflow

### Sprint 3 — Model Optimization

- Hyperparameter optimization using Optuna
- Feature importance analysis
- Feature selection
- Optimized model comparison
- Final model training
- Test dataset evaluation
- Model serialization

### Sprint 4 — Deployment and Monitoring

- Modular prediction pipeline
- Interactive Streamlit dashboard
- Prediction logging
- Statistical data drift detection
- Docker containerization
- GitHub integration
- Cloud deployment configuration

---

## ⚙️ Feature Engineering

Financial and behavioral features were engineered from historical customer records to improve the model's ability to identify default risk.

| Engineered Feature | Description |
|---|---|
| Average Bill Amount | Average bill amount across six months |
| Maximum Bill Amount | Highest historical bill amount |
| Average Payment Amount | Average payment across six months |
| Maximum Payment Amount | Highest historical payment |
| Average Credit Utilization | Average bill amount relative to credit limit |
| Current Credit Utilization | Latest bill amount relative to credit limit |
| Maximum Payment Delay | Maximum recorded repayment delay |
| Delayed Months | Number of months with positive repayment delay |
| Zero Payment Months | Number of months without payment |
| Bill Trend | Difference between recent and older bill amounts |
| Payment Trend | Difference between recent and older payment amounts |

Feature engineering increased the number of input features from 23 to 34 before categorical encoding.

---

## 🤖 Machine Learning Models

The following machine learning algorithms were evaluated:

- Dummy Classifier
- Logistic Regression
- Decision Tree
- Random Forest
- Gradient Boosting
- XGBoost
- LightGBM

### Class Imbalance Handling

The dataset contains an imbalanced target distribution. Multiple strategies were evaluated to understand their impact on model performance.

- Class Weighting
- Random Oversampling
- SMOTENC

Models were evaluated using stratified five-fold cross-validation.

---

## 📈 Model Evaluation Metrics

The following evaluation metrics were used:

- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC
- Average Precision
- Confusion Matrix

Average Precision was used as the primary model selection metric because of the imbalanced target distribution.

---

## 📋 Baseline Model Comparison

The following results represent cross-validation performance before hyperparameter optimization.

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Avg. Precision |
|---|---:|---:|---:|---:|---:|---:|
| LightGBM | 82.08% | 67.09% | 37.26% | 47.91% | 78.28% | 56.23% |
| Gradient Boosting | 82.25% | 68.01% | 37.37% | 48.23% | 78.61% | 56.03% |
| Random Forest | 81.62% | 64.55% | 37.52% | 47.45% | 76.75% | 53.59% |
| XGBoost | 81.18% | 62.56% | 37.24% | 46.68% | 76.43% | 53.37% |
| Logistic Regression | 80.97% | 64.87% | 30.53% | 41.51% | 76.46% | 51.47% |

Additional model configurations and class imbalance experiments are available in the reports directory.

---

## 🔍 Hyperparameter Optimization

Optuna was used to optimize the hyperparameters of shortlisted Gradient Boosting and LightGBM models.

The optimization objective was to maximize cross-validation Average Precision.

| Model | Baseline Avg. Precision | Optimized Avg. Precision |
|---|---:|---:|
| Gradient Boosting | 56.03% | 56.65% |
| LightGBM | 56.23% | 56.43% |

Gradient Boosting was selected as the final model based on its optimized Average Precision performance.

---

## 🧩 Feature Selection

Feature importance scores were used to select the most influential features.

| Attribute | Value |
|---|---:|
| Features Before Selection | 34 |
| Features After Selection | 15 |
| Feature Reduction | 55.88% |
| Average Precision Before Selection | 56.65% |
| Average Precision After Selection | 56.72% |

### Selected Features

1. Latest Repayment Status
2. Delayed Months
3. Maximum Payment Delay
4. Current Credit Utilization
5. Maximum Bill Amount
6. Credit Limit
7. Maximum Payment Amount
8. Bill Trend
9. Latest Bill Amount
10. Average Payment Amount
11. Previous Repayment Status
12. Average Credit Utilization
13. Age
14. Third Month Payment Amount
15. Second Month Payment Amount

---

## 🏆 Final Model Performance

**Selected Model:** Gradient Boosting Classifier

The optimized model with selected features achieved the following cross-validation results:

| Metric | Validation Score |
|---|---:|
| Accuracy | 82.22% |
| Precision | 68.02% |
| Recall | 37.05% |
| F1-Score | 47.97% |
| ROC-AUC | 78.79% |
| Average Precision | 56.72% |

Final test dataset results are available in:

```text
reports/final_model_evaluation.csv
```

### Optimized Hyperparameters

| Hyperparameter | Value |
|---|---:|
| n_estimators | 171 |
| learning_rate | 0.02320 |
| max_depth | 4 |
| min_samples_split | 8 |
| min_samples_leaf | 41 |
| subsample | 0.62982 |
| max_features | 0.99344 |
| random_state | 42 |

---

## 🧪 Experiment Tracking with MLflow

MLflow was integrated to manage and track machine learning experiments throughout the project.

### Tracked Information

- Model configurations
- Hyperparameters
- Cross-validation metrics
- Class imbalance strategies
- Optimization trials
- Feature selection experiments
- Final model artifacts

### Start MLflow Server

```bash
mlflow server --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlruns --host 127.0.0.1 --port 5000
```

Access the MLflow dashboard at:

```text
http://localhost:5000
```

---

## 📦 Data Version Control

DVC is used to manage dataset versions independently of Git.

### Tracked Data

- Raw dataset
- Processed training dataset
- Processed testing dataset

Check dataset version status:

```bash
dvc status
```

DVC metadata is maintained in the GitHub repository, while dataset contents are managed separately.

A DVC remote has not been configured, so restoring datasets on another machine requires access to the original data or the existing DVC cache.

---

## 🖥️ Streamlit Application

The project provides an interactive MLOps dashboard for model inference, performance analysis, and production monitoring.

### Live Inference

- Customer financial information
- Historical repayment status
- Monthly bill amounts
- Monthly payment amounts
- Default or Non-Default prediction
- Estimated default probability

### Model Lineage & Metrics

- Baseline model comparison
- Optimized model comparison
- Feature selection comparison
- Final model evaluation
- Feature importance

### Data Drift & Monitoring

- Logged inference count
- Number of monitored features
- Number of drifted features
- Statistical drift analysis
- Data drift reports

### Sidebar

- Active model information
- Validation accuracy
- ROC-AUC
- Average Precision
- Selected feature count
- Model artifact size
- Model selection rationale

---

## 📡 Prediction Logging

Every submitted prediction is recorded in:

```text
logs/predictions.csv
```

The prediction log contains:

- Timestamp
- Customer input features
- Predicted class
- Estimated default probability

Prediction logs are used as production data for statistical drift monitoring.

---

## 🛡️ Data Drift Monitoring

The application implements data drift detection using the Kolmogorov-Smirnov two-sample statistical test.

Production feature distributions are compared against reference training feature distributions.

### Monitoring Criteria

| Condition | Interpretation |
|---|---|
| p-value < 0.05 | Potential Data Drift |
| p-value ≥ 0.05 | No Statistically Significant Drift Detected |

Monitoring results are stored in:

```text
reports/data_drift_report.csv
```

Reliable drift detection requires sufficient production samples. Data drift detection does not directly measure model accuracy or performance degradation.

---

## 🚀 Installation and Local Execution

### 1. Clone the Repository

```bash
git clone https://github.com/Adittya27/credit-card-default-risk-prediction.git
```

### 2. Navigate to the Project Directory

```bash
cd credit-card-default-risk-prediction
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Virtual Environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Streamlit Application

```bash
python -m streamlit run app/app.py
```

Open the application at:

```text
http://localhost:8501
```

The saved model artifacts must be available in the models directory.

The processed training dataset is additionally required for data drift monitoring.

---

## 🐳 Docker Deployment

The application is containerized using Docker to provide a portable and isolated execution environment.

### Docker Configuration

| Attribute | Configuration |
|---|---|
| Base Image | Python 3.10 Slim |
| Application Framework | Streamlit |
| Default Application Port | 8501 |
| Container Environment | Linux |
| Model Serialization | Joblib |
| Local Persistent Storage | Bind Mounts |

### Build Docker Image

```bash
docker build -t credit-card-default-prediction:1.0 .
```

### Run Docker Container

```powershell
docker run -d --name credit-card-app -p 127.0.0.1:8501:8501 -v "${PWD}/logs:/app/logs" -v "${PWD}/reports:/app/reports" -v "${PWD}/data/processed:/app/data/processed:ro" credit-card-default-prediction:1.0
```

### Access Application

```text
http://localhost:8501
```

### Docker Management Commands

```bash
docker images
docker ps
docker logs credit-card-app
docker stop credit-card-app
docker start credit-card-app
```

Docker bind mounts preserve local prediction logs and monitoring reports outside the container.

---

## ☁️ Cloud Deployment

The application is configured for Docker-based cloud deployment using Render.

### Deployment Workflow

```text
GitHub Repository
        │
        ▼
   Render Cloud
        │
        ▼
   Docker Build
        │
        ▼
 Streamlit Container
        │
        ▼
 Public Application URL
```

### Deployment Configuration

| Setting | Value |
|---|---|
| Cloud Platform | Render |
| Runtime | Docker |
| Repository | GitHub |
| Branch | main |
| Dockerfile | ./Dockerfile |
| Application Host | 0.0.0.0 |
| Application Port | Dynamically Assigned |

### Deployment Status

- Local Streamlit Deployment: Completed
- Local Docker Deployment: Completed
- Render Cloud Deployment: Completed

### Live Application

[Launch Credit Card Default Risk Prediction System](https://credit-card-default-risk-prediction.onrender.com/)

---

## 💡 Key Project Highlights

- End-to-end machine learning development lifecycle
- Multiple classification algorithms and model comparison
- Class imbalance experimentation
- Financial and behavioral feature engineering
- Optuna-based hyperparameter optimization
- Feature importance-based feature selection
- MLflow experiment tracking
- DVC dataset version control
- Modular machine learning pipeline
- Interactive MLOps dashboard
- Production prediction logging
- Statistical data drift monitoring
- Docker-based application deployment
- Cloud-ready application configuration

---

## ⚠️ Project Limitations

- The dataset represents historical credit card customer behavior.
- Model performance may vary across different customer populations.
- The imbalanced target distribution affects default detection performance.
- The final model has relatively low recall for default customers.
- Estimated default probabilities have not been calibrated.
- Feature selection was performed using the training dataset before subsequent cross-validation, which may introduce optimistic validation estimates.
- Data drift monitoring requires sufficient production samples.
- Actual production model performance requires verified default outcomes.
- DVC remote storage has not been configured.
- Cloud prediction logs may not persist across container restarts.
- Cloud-based monitoring requires access to the reference dataset and evaluation reports.
- Dependency versions are not fully pinned.

This project is intended for educational and portfolio purposes and should not be used for real-world lending or credit approval decisions.

---

## 👨‍💻 Author

**Aditya Bommena**

Machine Learning | Artificial Intelligence | MLOps

GitHub: https://github.com/Adittya27

---

⭐ If you find this project useful, consider starring the repository.