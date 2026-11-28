# Credit Card Default Risk Prediction System

An end-to-end Machine Learning and MLOps project designed to predict the likelihood of credit card customers defaulting on their payments using historical financial information and repayment behaviour.

The project covers the complete machine learning lifecycle, including data preprocessing, exploratory data analysis, feature engineering, model development, hyperparameter optimization, feature selection, application development, experiment tracking, data version control and model monitoring.

## 1. Problem Statement

Credit card payment defaults pose significant financial risks to financial institutions. Identifying customers with a higher likelihood of default can support credit risk assessment and risk management.

This project develops a binary classification model that predicts whether a customer is likely to default on their credit card payment in the following month.

## 2. Project Objectives

- Understand customer financial characteristics and repayment behaviour.
- Perform exploratory data analysis and identify important risk indicators.
- Develop meaningful features using historical financial data.
- Train and compare multiple machine learning classification models.
- Address class imbalance using different sampling and weighting techniques.
- Optimize model performance through hyperparameter tuning.
- Identify the most influential features through feature selection.
- Develop an interactive prediction application using Streamlit.
- Track machine learning experiments using MLflow.
- Implement data version control using DVC.
- Monitor incoming data distributions through data drift detection.

## 3. Dataset Description

The dataset contains 30,000 customer records with 25 original columns, including customer identifiers, demographic information, financial information, repayment history and the target variable.

| Feature | Description |
|---|---|
| ID | Unique customer identifier |
| LIMIT_BAL | Available credit limit |
| SEX | Customer gender |
| EDUCATION | Education level |
| MARRIAGE | Marital status |
| AGE | Customer age |
| PAY_0, PAY_2–PAY_6 | Historical repayment status |
| BILL_AMT1–BILL_AMT6 | Historical monthly bill amounts |
| PAY_AMT1–PAY_AMT6 | Historical monthly payment amounts |
| Default | Default payment status |

### Target Variable

| Class | Description | Records | Percentage |
|---|---|---:|---:|
| 0 | Non-Default | 23,364 | 77.88% |
| 1 | Default | 6,636 | 22.12% |

The dataset exhibits class imbalance, with non-default customers representing the majority class.

## 4. Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Development Environment | VS Code, Jupyter Notebook |
| Data Manipulation | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn, XGBoost, LightGBM |
| Imbalance Handling | Imbalanced-learn |
| Hyperparameter Optimization | Optuna |
| Experiment Tracking | MLflow |
| Data Version Control | DVC |
| Model Serialization | Joblib |
| Application Development | Streamlit |
| Statistical Monitoring | SciPy |
| Version Control | Git, GitHub |

## 5. Project Architecture

```text
Raw Dataset
     |
     v
Data Cleaning and Exploratory Data Analysis
     |
     v
Train-Test Split
     |
     v
Feature Engineering and Preprocessing
     |
     v
Model Training and Cross-Validation
     |
     v
Class Imbalance Handling
     |
     v
Model Comparison
     |
     v
Hyperparameter Optimization
     |
     v
Feature Selection
     |
     v
Final Model Evaluation
     |
     v
Model Serialization
     |
     v
Streamlit Application
     |
     v
Prediction Logging
     |
     v
Data Drift Monitoring
```

MLflow, DVC and Git support experiment tracking, data versioning and source code management throughout the project lifecycle.

## 6. Project Structure

```text
CREDIT CARD/
│
├── .dvc/
│
├── app/
│   └── app.py
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── processed.dvc
│
├── models/
│   ├── model.pkl
│   └── selected_features.pkl
│
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_model_building.ipynb
│   └── 03_model_optimization.ipynb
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
├── src/
│   ├── preprocessing.py
│   ├── train.py
│   ├── predict.py
│   ├── logger.py
│   └── monitoring.py
│
├── logs/
│   └── predictions.csv
│
├── .gitignore
├── requirements.txt
└── README.md
```

Local datasets, prediction logs, virtual environments and experiment artifacts are excluded from Git where appropriate.

## 7. Project Methodology

The project follows a structured four-sprint development methodology.

### Sprint 1 — Data Understanding and Preprocessing

The first sprint focuses on understanding the dataset, identifying data quality issues and preparing the data for machine learning.

#### Data Cleaning

- Inspected dataset dimensions, data types and statistical summaries.
- Standardized column names and categorical values.
- Checked for missing values and duplicate records.
- Removed the customer identifier from the feature set.
- Encoded the target variable into binary values.
- Standardized unknown categorical values.
- Retained valid extreme financial observations.

Identical feature profiles belonging to different customer identifiers were retained as distinct customer records.

#### Exploratory Data Analysis

- Univariate analysis.
- Bivariate analysis.
- Target variable distribution analysis.
- Numerical and categorical feature analysis.
- Correlation analysis.
- Skewness analysis.
- Outlier detection.
- Repayment behaviour analysis.

#### Feature Engineering

Eleven additional features were created to capture customer financial behaviour.

| Engineered Feature | Description |
|---|---|
| avg_bill_amt | Average historical bill amount |
| max_bill_amt | Maximum historical bill amount |
| avg_pay_amt | Average historical payment amount |
| max_pay_amt | Maximum historical payment amount |
| avg_credit_utilization | Average bill amount divided by credit limit |
| current_credit_utilization | Most recent bill amount divided by credit limit |
| max_pay_delay | Maximum positive repayment delay |
| delayed_months | Number of months with delayed payments |
| zero_payment_months | Number of months with zero payments |
| bill_trend | Difference between recent and oldest bill amounts |
| payment_trend | Difference between recent and oldest payment amounts |

#### Data Preprocessing

- One-Hot Encoding for categorical features.
- Robust Scaling for models requiring numerical scaling.
- ColumnTransformer for preprocessing.
- Stratified train-test splitting.
- Training-only fitting of preprocessing transformations.

#### Train-Test Split

| Dataset | Records | Percentage |
|---|---:|---:|
| Training | 24,000 | 80% |
| Testing | 6,000 | 20% |
| Total | 30,000 | 100% |

The processed datasets were saved and tracked using DVC.

### Sprint 2 — Model Building and Evaluation

The second sprint focuses on training, evaluating and comparing machine learning models.

#### Models Implemented

- Dummy Classifier
- Logistic Regression
- Decision Tree
- Random Forest
- Gradient Boosting
- XGBoost
- LightGBM

#### Class Imbalance Handling

The following strategies were evaluated across applicable models:

- Original class distribution
- Class weighting
- Random Oversampling
- SMOTENC

Resampling was performed within cross-validation pipelines to prevent resampling-related validation leakage.

#### Evaluation Strategy

Stratified 5-fold cross-validation was used to evaluate model performance on the training dataset.

The following evaluation metrics were considered:

- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC
- Average Precision

Average Precision was selected as the primary model comparison metric because of the imbalanced target distribution.

#### Baseline Model Comparison

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Average Precision |
|---|---:|---:|---:|---:|---:|---:|
| LightGBM | 0.8208 | 0.6709 | 0.3726 | 0.4791 | 0.7828 | 0.5623 |
| Gradient Boosting | 0.8225 | 0.6801 | 0.3737 | 0.4823 | 0.7861 | 0.5603 |
| Random Forest | 0.8162 | 0.6455 | 0.3752 | 0.4745 | 0.7675 | 0.5359 |
| XGBoost | 0.8118 | 0.6256 | 0.3724 | 0.4668 | 0.7643 | 0.5337 |
| Logistic Regression | 0.8097 | 0.6487 | 0.3053 | 0.4151 | 0.7646 | 0.5147 |
| Decision Tree | 0.7272 | 0.3894 | 0.4104 | 0.3996 | 0.6141 | 0.2905 |

A total of 21 classification model configurations were evaluated, excluding the Dummy Classifier benchmark.

All model configurations, parameters and evaluation metrics were tracked using MLflow.

### Sprint 3 — Model Optimization and Feature Selection

The third sprint focuses on improving model performance through hyperparameter optimization and feature selection.

#### Hyperparameter Optimization

Optuna was used to optimize the Gradient Boosting and LightGBM classifiers.

- Optimization algorithm: Tree-structured Parzen Estimator (TPE)
- Objective metric: Average Precision
- Cross-validation: Stratified 5-fold
- Optimization trials: 30 per model
- Experiment tracking: MLflow

#### Optimization Results

| Model | Baseline AP | Optimized AP |
|---|---:|---:|
| Gradient Boosting | 0.5603 | 0.5665 |
| LightGBM | 0.5623 | 0.5643 |

Gradient Boosting was selected as the final model based on its optimized Average Precision score.

#### Best Hyperparameters

| Hyperparameter | Value |
|---|---:|
| n_estimators | 171 |
| learning_rate | 0.0232008675 |
| max_depth | 4 |
| min_samples_split | 8 |
| min_samples_leaf | 41 |
| subsample | 0.6298202575 |
| max_features | 0.9934434683 |
| random_state | 42 |

#### Feature Selection

Feature importance scores generated by the optimized Gradient Boosting classifier were used to identify influential features.

Features with importance scores greater than or equal to 0.01 were selected.

| Parameter | Result |
|---|---:|
| Original features after feature engineering | 34 |
| Selected features | 15 |
| Removed features | 19 |
| Feature reduction | 55.88% |

#### Selected Features

| Rank | Feature | Importance |
|---:|---|---:|
| 1 | pay_0 | 0.508499 |
| 2 | delayed_months | 0.111543 |
| 3 | max_pay_delay | 0.103272 |
| 4 | current_credit_utilization | 0.025335 |
| 5 | max_bill_amt | 0.022303 |
| 6 | limit_bal | 0.021647 |
| 7 | max_pay_amt | 0.020321 |
| 8 | bill_trend | 0.017167 |
| 9 | bill_amt1 | 0.016988 |
| 10 | avg_pay_amt | 0.016314 |
| 11 | pay_2 | 0.012861 |
| 12 | avg_credit_utilization | 0.011901 |
| 13 | age | 0.010925 |
| 14 | pay_amt3 | 0.010690 |
| 15 | pay_amt2 | 0.010203 |

The three most influential features account for approximately 72.33% of the model's feature importance.

#### Feature Selection Results

| Metric | All Features | Selected Features |
|---|---:|---:|
| Accuracy | 0.8218 | 0.8222 |
| Precision | 0.6780 | 0.6802 |
| Recall | 0.3705 | 0.3705 |
| F1-Score | 0.4791 | 0.4797 |
| ROC-AUC | 0.7876 | 0.7879 |
| Average Precision | 0.5665 | 0.5672 |
| Training AP | 0.6119 | 0.6065 |
| Validation AP | 0.5665 | 0.5672 |
| Train-Validation AP Gap | 0.0454 | 0.0393 |

Feature selection reduced model input dimensionality while maintaining comparable predictive performance and reducing the observed training-validation performance gap.

#### Final Model Performance

**Final Model: Gradient Boosting Classifier**

| Metric | Cross-Validation Score |
|---|---:|
| Accuracy | 82.22% |
| Precision | 68.02% |
| Recall | 37.05% |
| F1-Score | 47.97% |
| ROC-AUC | 78.79% |
| Average Precision | 56.72% |

The final model was evaluated on the held-out test dataset containing 6,000 customer records.

The test evaluation results are available in:

- `reports/final_model_evaluation.csv`
- `reports/validation_test_comparison.csv`

#### Model Serialization

The final trained model and selected feature list were serialized using Joblib.

```text
models/model.pkl
models/selected_features.pkl
```

### Sprint 4 — Deployment and MLOps

The fourth sprint focuses on converting the trained machine learning model into a functional prediction application with reusable modules and monitoring capabilities.

#### Modular Implementation

| Module | Responsibility |
|---|---|
| preprocessing.py | Feature engineering and feature selection |
| train.py | Model training, experiment tracking and serialization |
| predict.py | Model loading and prediction |
| logger.py | Prediction logging |
| monitoring.py | Data drift detection |
| app.py | Streamlit user interface |

#### Streamlit Application

An interactive web application was developed using Streamlit.

The application accepts:

- Customer credit limit
- Customer age
- Historical repayment status
- Historical bill amounts
- Historical payment amounts

The application generates:

- Default or non-default prediction
- Estimated default probability
- Feature-level data drift report

The application has been deployed and tested locally.

## 8. Experiment Tracking with MLflow

MLflow was integrated into the model development workflow to track and compare machine learning experiments.

### Tracked Information

- Model names
- Model hyperparameters
- Cross-validation metrics
- Class imbalance strategies
- Optimization trials
- Training dataset size
- Selected feature count
- Final model evaluation metrics
- Model artifacts

MLflow enables centralized experiment management and reproducibility.

## 9. Data Version Control with DVC

DVC was implemented to manage dataset versions separately from source code.

### Tracked Data

- Original raw dataset
- Processed training dataset
- Processed testing dataset

DVC supports reproducibility by maintaining dataset version information alongside Git commits.

Dataset storage is currently managed locally. A remote DVC storage location has not been configured.

## 10. Prediction Logging

Every prediction generated through the Streamlit application is recorded in a local CSV file.

```text
logs/predictions.csv
```

### Logged Information

- Customer input features
- Prediction timestamp
- Predicted class
- Estimated default probability

Prediction logs are excluded from Git to prevent publishing customer-level input records.

## 11. Data Drift Monitoring

Data drift detection was implemented using the two-sample Kolmogorov-Smirnov (KS) test.

The monitoring module compares the distribution of selected features in the training dataset with incoming logged prediction data.

| Parameter | Description |
|---|---|
| Reference Dataset | Training dataset |
| Production Dataset | Logged application inputs |
| Monitoring Method | Kolmogorov-Smirnov Test |
| Significance Level | 0.05 |
| Monitored Features | 15 |

A feature is flagged for potential drift when its p-value is less than 0.05.

The monitoring results are displayed in the Streamlit application and saved to:

```text
reports/data_drift_report.csv
```

Data drift monitoring identifies potential changes in input distributions. Actual model performance monitoring requires observed customer default outcomes.

## 12. Installation and Execution

### Prerequisites

- Python 3.10
- Git
- VS Code
- Access to the project datasets for training and drift monitoring

### Step 1: Create a Virtual Environment

```powershell
python -m venv venv
```

### Step 2: Activate the Virtual Environment

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 3: Install Dependencies

```powershell
pip install -r requirements.txt
```

### Step 4: Start the MLflow Server

```powershell
mlflow server --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlruns --host 127.0.0.1 --port 5000
```

Open the MLflow dashboard in a browser:

```text
http://127.0.0.1:5000
```

### Step 5: Train the Model

Open a separate terminal from the project root.

Ensure the processed training dataset and selected feature artifact are available before executing:

```powershell
python src/train.py
```

### Step 6: Run Predictions

Ensure the processed testing dataset and saved model artifacts are available.

```powershell
python -m src.predict
```

### Step 7: Launch the Streamlit Application

```powershell
python -m streamlit run app/app.py
```

Open the application in a browser:

```text
http://localhost:8501
```

### Step 8: Run Data Drift Monitoring

Generate predictions through the Streamlit application before executing:

```powershell
python -m src.monitoring
```

The monitoring module requires the processed training dataset and generated prediction logs.

## 13. Key Findings

- Historical repayment behaviour is the strongest predictor of credit card default in the selected model.
- Recent repayment status, delayed payment frequency and maximum repayment delay contribute substantially to model predictions.
- Credit utilization provides useful information for credit risk assessment.
- Gradient Boosting achieved the highest optimized Average Precision among the two tuned models.
- Feature selection reduced the number of input features by 55.88% while maintaining comparable validation performance.
- Experiment tracking and data version control improved the organization and reproducibility of the machine learning workflow.

## 14. Project Limitations

- The dataset contains an imbalanced target distribution.
- The final model has relatively low recall, indicating that some actual default cases are not identified.
- The model's estimated probabilities have not been calibrated.
- Feature selection was performed before its subsequent cross-validation evaluation, which may introduce optimistic validation estimates.
- Exploratory analysis was performed before the train-test split.
- Identical customer feature profiles may exist across training and testing partitions.
- Data drift results require sufficiently large and representative incoming data samples.
- Actual model performance monitoring requires observed default outcomes.
- DVC remote storage and cloud deployment have not been configured.
- Exact deployment dependency compatibility has not been verified.

## 15. Conclusion

This project demonstrates an end-to-end machine learning workflow for credit card default risk prediction, integrating data preprocessing, exploratory data analysis, feature engineering, classification models, hyperparameter optimization, feature selection, application development and MLOps practices.

The final Gradient Boosting model was integrated into a Streamlit application that supports interactive predictions, prediction logging and data drift monitoring.

The project demonstrates the practical implementation of machine learning systems beyond model development, with an emphasis on reproducibility, modularity, experiment management and monitoring.

## Disclaimer

This project was developed for educational and research purposes. It is not intended for real-world lending decisions, automated credit approvals or financial decision-making without additional validation, fairness assessment and regulatory compliance.