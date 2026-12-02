# Credit Scoring Model — CodeAlpha Machine Learning Internship (Task 1)

## Overview
This project predicts an individual's creditworthiness (loan default vs. non-default) using historical financial and borrower data. Multiple supervised classification models are trained, compared, and evaluated to identify high-risk applicants reliably despite class imbalance.

## Dataset
- **Source:** [Credit Risk Dataset on Kaggle](https://www.kaggle.com/datasets/laotse/credit-risk-dataset) (`credit_risk_dataset.csv`)
- **Size:** 32,581 records with 12 financial and demographic attributes (`person_age`, `person_income`, `loan_amnt`, `loan_int_rate`, `loan_grade`, `cb_person_cred_hist_length`, etc.)
- **Target Variable:** `loan_status` (`0` = Creditworthy / Non-Default, `1` = Default)

## Workflow & Methodology
1. **Data Cleaning:** Removed duplicate rows and unrealistic outliers (`person_age > 100`, `person_emp_length > 60`). Handled missing values (`person_emp_length`, `loan_int_rate`) using training-set median imputation to prevent data leakage.
2. **Encoding & Splitting:** Applied ordinal encoding to `loan_grade` (`A–G`), binary mapping to `cb_person_default_on_file`, and one-hot encoding to categorical features. Split data 80/20 using stratified sampling (`stratify=y`).
3. **Feature Engineering:** Created four financial health ratios:
   - `credit_hist_to_age`
   - `emp_stability_ratio`
   - `annual_interest_burden`
   - `interest_to_income`
4. **Model Training & Comparison:**
   - Logistic Regression (with `StandardScaler` pipeline)
   - Decision Tree Classifier
   - Random Forest Classifier (best performer)
5. **Evaluation:** Compared all models using **Accuracy, Precision, Recall, F1-Score, ROC-AUC**, Confusion Matrix, and Top-10 Feature Importance plots.

## Tech Stack
- Python, Pandas, NumPy
- Scikit-learn, Joblib
- Matplotlib, Seaborn

## How to Run
1. Download `credit_risk_dataset.csv` from the Kaggle link above.
2. Open the `.ipynb` notebook in Google Colab or Kaggle Notebooks.
3. Update the CSV file path in Cell 1 if needed and run all cells sequentially.
