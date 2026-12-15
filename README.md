# DSPristine Employee Retention Predictor

An end-to-end HR analytics prototype for Dyashin Technosoft's DSPristine HRMS. The application learns patterns from historical employee records and gives HR teams an early-warning signal for possible attrition.

> The included fallback data is synthetic demo data. Replace it with approved historical data before business use.

## Dashboard Screenshots

### 1. Overview
![Dashboard Overview](screenshots/overview.png)

### 2. EDA & Key Drivers
![EDA and Key Drivers](screenshots/eda.png)

### 3. Predict Employee
![Employee Prediction](screenshots/prediction.png)

### 4. At-Risk Employees
![At-Risk Employees](screenshots/at-risk.png)

---



## What the project does

1. Loads an uploaded CSV. Without one, it uses `data/employee_attrition.csv` if present, or creates reproducible demo data.
2. Validates required columns, splits data 75/25, and preserves the attrition ratio.
3. Imputes and scales numeric fields; imputes and one-hot encodes categorical fields.
4. Trains a class-balanced Logistic Regression model.
5. Produces leave probabilities for the test sample.
6. Tests thresholds from `0.20` to `0.80` and selects one balancing recall (65%) and precision (35%).
7. Shows performance, EDA, model drivers, individual predictions, and an exportable at-risk list.

The recall-focused design aims to reduce missed at-risk employees, accepting that HR may review some additional low-risk employees.

## Dashboard features

### Overview

- Employee count, attrition rate, recall, and tuned alert threshold
- First 20 loaded records
- Download loaded data as CSV

### EDA & Key Drivers

- Attrition distribution chart
- Correlation heatmap for numeric variables and attrition
- Top 10 drivers ranked by absolute Logistic Regression coefficient
- Signed-impact bar chart and driver table

A positive coefficient indicates higher modeled leave risk; a negative coefficient indicates lower risk. Larger absolute values indicate stronger influence, subject to the dataset. Categorical fields appear as encoded names such as `cat__MaritalStatus_Single`.

### Predict Employee

The form accepts age, marital status, distance from home, department, job role, business travel, job satisfaction (1–4), years at company, years since promotion, and monthly income. The result is either `LEAVE RISK` or `STAY`, along with estimated leave probability.

### At-Risk List

Displays test-sample employees above the tuned threshold, highest probability first, and downloads them as `at_risk_employees.csv`.

## Required CSV columns

Use these exact names:

| Column | Type | Example |
|---|---|---|
| `Age` | Numeric | `34` |
| `MaritalStatus` | Text | `Single` |
| `DistanceFromHome` | Numeric | `10` |
| `Department` | Text | `Research & Development` |
| `JobRole` | Text | `Research Scientist` |
| `BusinessTravel` | Text | `Travel_Rarely` |
| `JobSatisfaction` | Numeric, 1–4 | `3` |
| `YearsAtCompany` | Numeric | `5` |
| `YearsSincePromotion` | Numeric | `2` |
| `MonthlyIncome` | Numeric | `5000` |
| `Attrition` | `Yes` or `No` | `Yes` |

`Attrition` is currently required for training, evaluation, EDA, and threshold tuning. Missing feature values are handled by the pipeline; rows with missing targets are excluded.

## How to start the project

Open PowerShell and run these commands from the project folder:

```powershell
cd C:\Users\NITHIN\Desktop\Internship
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

What each command does:

1. Creates a Python virtual environment named `.venv`.
2. Activates the virtual environment.
3. Installs the project dependencies from `requirements.txt`.
4. Starts the Streamlit application.

After starting, open the local URL shown in the terminal, usually:

```text
http://localhost:8501
```

To stop the application, press `Ctrl + C` in the PowerShell window.

If PowerShell blocks activation, run this once in PowerShell and then activate again:

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

## Files

```text
Internship/
├── app.py            # Interface, data loading, training, and predictions
├── requirements.txt  # Dependencies
└── README.md         # Project guide
```

Optional data path: `data/employee_attrition.csv`.

## Model details

- Numeric preprocessing: median imputation and standard scaling
- Categorical preprocessing: most-frequent imputation and one-hot encoding
- Classifier: Logistic Regression with `class_weight="balanced"`
- Split: 75% train / 25% test
- Random seed: `42`

The dashboard emphasizes recall and threshold selection. Accuracy and ROC-AUC imports are available for extending the reporting layer.

## Business interpretation

Use high-risk results to guide supportive conversations about workload, career progression, manager support, travel, compensation, and satisfaction. The model identifies patterns; it does not explain an individual's actual intentions.

## Responsible use and production improvements

Do not automate termination, compensation, promotion, or discipline with this system. Before production deployment, obtain HR/data-governance approval, protect sensitive data, audit false-positive and false-negative rates across groups, monitor drift, add explanations and audit logs, and retrain through a controlled process. Use predictions to offer support, never to penalize employees.

## Current limitations

- Only Logistic Regression is implemented; Decision Tree comparison is not yet included.
- The at-risk view scores the held-out test sample, not a separate live scoring job.
- No employee ID is required, so rows are identified only by feature values.
- Synthetic fallback data is for demonstration and cannot measure real-world model performance.
