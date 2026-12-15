# Employee Retention Predictor — Interview Guide

This document explains the project in simple language so you can understand it and discuss it in an interview.

## 1. One-minute project explanation

“I built an Employee Retention Predictor for Dyashin Technosoft’s DSPristine HRMS product. The purpose is to identify employees who may be at risk of resigning so HR can have supportive conversations with them early. The application accepts employee data, cleans and encodes it, trains a Logistic Regression classification model, predicts the probability of attrition, shows the important factors, and generates an at-risk employee list. I used Python, Pandas, Scikit-learn, Seaborn, Matplotlib, and Streamlit.”

## 2. What business problem does it solve?

Employee turnover is expensive because the company must recruit, interview, train, and onboard replacements. The system helps HR move from a reactive approach—acting after an employee resigns—to a proactive approach—identifying possible risk early and offering support.

The system does not decide whether an employee should be fired or promoted. It only provides a decision-support signal for HR.

## 3. What data is used?

Each row represents one employee. The project uses:

- Demographics: age, marital status, and distance from home
- Job information: department, job role, and business travel
- Work experience: years at company and years since promotion
- Employee experience: job satisfaction
- Compensation: monthly income
- Target: attrition, where `Yes` means the employee left and `No` means the employee stayed

The current app can use an uploaded CSV. If no real CSV is supplied, it creates synthetic demo data so the application can still be demonstrated.

## 4. How the application works

The complete flow is:

```text
Employee CSV
     ↓
Validate columns and values
     ↓
Clean numeric and categorical data
     ↓
Split into training and test data
     ↓
Train Logistic Regression model
     ↓
Calculate leave probability
     ↓
Tune risk threshold
     ↓
Show Stay / Leave Risk and key drivers
```

## 5. Explanation of the important code sections

### Feature lists

`FEATURES` contains the columns used by the model. `NUMERIC` and `CATEGORICAL` separate numbers from text because they need different preprocessing.

### Demo data

`demo_data()` creates sample records when the user has no dataset. It is not real Dyashin data. It is only for testing the application interface and model workflow.

The app also checks that `YearsSincePromotion` is not greater than `YearsAtCompany`, because that would be logically inconsistent.

### Data loading

`load_data()` first checks whether the user uploaded a CSV. If not, it checks for `data/employee_attrition.csv`. If neither exists, it uses demo data.

### Preprocessing

The model cannot directly understand values such as `Single` or `Research Scientist`, so the pipeline prepares them:

- Numeric missing values are replaced with the median.
- Numeric values are standardized so variables with large numbers do not dominate unnecessarily.
- Categorical missing values are replaced with the most common value.
- Text categories are converted into binary one-hot encoded columns.

This preprocessing is inside the scikit-learn Pipeline so the same steps are applied consistently during training and prediction.

### Train/test split

The historical data is divided into:

- 75% training data: used to learn patterns
- 25% test data: used to evaluate the model on records it did not train on

`stratify=y` keeps the proportion of employees who left similar in both groups. `random_state=42` makes the split repeatable.

### Logistic Regression

Although its name contains “regression,” Logistic Regression is commonly used for binary classification. Here, the two classes are:

- `0`: Stay / No attrition
- `1`: Leave / Yes attrition

The model outputs a probability between 0 and 1. For example, `0.76` means the model estimates a 76% leave probability based on learned patterns.

`class_weight="balanced"` gives extra attention to the attrition class when the dataset contains more employees who stayed than employees who left.

### Threshold tuning

The default classification threshold is often 0.50. This project tests thresholds from 0.20 to 0.80 instead.

If the probability is greater than or equal to the selected threshold, the employee is marked `At Risk`. The project gives more importance to recall than precision because missing a genuinely at-risk employee may be more costly than reviewing an additional low-risk employee.

Example:

```text
Leave probability = 0.76
Alert threshold   = 0.20
Result            = At Risk
```

### Key driver analysis

Logistic Regression assigns coefficients to processed features. The absolute size of a coefficient represents how strongly that feature influences the model. The sign indicates direction:

- Positive coefficient: increases predicted leave risk
- Negative coefficient: decreases predicted leave risk

This is model influence, not proof that one factor directly causes resignation.

## 6. What each dashboard tab does

### Overview

Shows employee count, attrition rate, recall, threshold, sample records, and a download button.

### EDA & Key Drivers

Shows the attrition distribution, numeric correlation heatmap, and the top model drivers.

### Predict Employee

Lets the user enter one employee’s details. After clicking **Predict retention risk**, the app displays `STAY` or `LEAVE RISK` with a probability.

### At-Risk List

Shows employees from the test sample whose predicted probability crosses the threshold. The list can be downloaded as a CSV for HR review.

## 7. Metrics to know for the interview

### Accuracy

The percentage of all predictions that are correct. It can be misleading when attrition is imbalanced.

### Precision

Of the employees predicted as at risk, how many actually left?

```text
Precision = True Positives / (True Positives + False Positives)
```

### Recall

Of the employees who actually left, how many did the model identify?

```text
Recall = True Positives / (True Positives + False Negatives)
```

Recall is especially important in this project because the goal is to find as many possible at-risk employees as practical.

Recall can technically reach 100% if the model marks almost everyone as at risk, for example by using a very low threshold. That does not automatically mean the model is good: HR may then receive many false alarms. A useful model balances recall with precision and business capacity. This project therefore tunes the threshold using both recall and precision, with more weight given to recall.

### ROC-AUC

Measures how well the model separates employees who left from employees who stayed across many thresholds. A value near 0.5 is weak; a higher value is better.

## 8. Likely interview questions and answers

### Why did you choose Logistic Regression?

“It is suitable for binary classification, produces probabilities, is relatively easy to interpret, and provides coefficients for key-driver analysis. Interpretability is important in HR because stakeholders need to understand why a prediction was made.”

### Why not use accuracy alone?

“Attrition datasets are often imbalanced. A model could achieve high accuracy by mostly predicting that employees will stay while missing employees who leave. I focused more on recall and also considered precision.”

### Why did you tune the threshold?

“A threshold of 0.50 is not always best for the business objective. Since this is an early-warning system, I wanted to prioritize recall and find more potential at-risk employees.”

### What is one-hot encoding?

“It converts a text category into separate binary columns. For example, the department value `IT` becomes a feature such as `Department_IT` with a value of 1 or 0.”

### What is data leakage?

“Data leakage happens when information that would not be available at prediction time enters model training. It causes unrealistically good results. I use a pipeline and a train/test split to reduce this risk, but production data design still needs careful review.”

### Does the model prove that low salary causes attrition?

“No. The model finds associations that help prediction. Coefficients do not prove causation. HR should validate the result through employee feedback and business analysis.”

### What would you improve next?

“I would compare Logistic Regression with Decision Tree and other models, add cross-validation and stronger evaluation reports, include employee IDs safely for operational exports, add fairness checks, monitor data drift, and connect the model to a controlled DSPristine scoring workflow.”

## 9. Important limitations to mention honestly

- Demo data is synthetic and does not represent actual Dyashin employees.
- The current app trains when it starts and scores the held-out test sample.
- The current model is a baseline Logistic Regression model.
- Predictions are not guaranteed outcomes.
- The uploaded data must contain the target `Attrition` column for training.
- The app should not be used for automated employment decisions.

## 10. Strong closing statement

“This project demonstrates how DSPristine could evolve from a record-keeping system into an intelligent HR decision-support product. The model helps HR identify risk early, understand important patterns, and prioritize supportive retention actions while keeping humans responsible for the final decision.”
