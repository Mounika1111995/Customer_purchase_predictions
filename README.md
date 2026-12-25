
# Customer Purchase Intention Prediction

## 1. Project Overview

This project predicts whether an online shopping session
will result in a purchase using machine learning classification.

The project demonstrates the complete machine learning
workflow from exploratory data analysis to deployment.

## 2. Business Problem

E-commerce businesses want to understand which browsing
sessions are more likely to result in a purchase.

This model estimates purchase intention using browsing
activity and visitor information.

## 3. Dataset

Dataset: Online Shoppers Purchasing Intention Dataset

Source:
https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset

Target column: Revenue

- True: Purchase
- False: No Purchase

The dataset contains 12,330 sessions and 17 input features.

## 4. Technologies

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- Streamlit

## 5. Machine Learning Workflow

1. Business problem definition
2. Data collection and inspection
3. Missing-value and duplicate analysis
4. Exploratory data analysis
5. Target distribution analysis
6. Train/test splitting
7. Numerical and categorical preprocessing
8. Model comparison
9. Hyperparameter tuning
10. Model evaluation
11. Feature importance analysis
12. Model serialization
13. Streamlit deployment

## 6. Classification Models

- Logistic Regression
- Decision Tree
- Random Forest
- Extra Trees

Random Forest hyperparameters are tuned using
GridSearchCV and average precision.

## 7. Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Average precision
- Confusion matrix

Accuracy is not sufficient by itself because the
purchase class is less common than the no-purchase class.

## 8. Project Structure

customer-purchase-prediction/
    notebooks/
        customer_purchase_prediction.ipynb
    models/
        best_model.joblib
    reports/
        model_metrics.txt
    src/
        train_model.py
    app.py
    requirements.txt
    README.md

## 9. Installation

Create a virtual environment and install dependencies:

    python -m venv .venv

Windows:

    .venv\Scripts\activate

Linux:

    source .venv/bin/activate

Install libraries:

    pip install -r requirements.txt

## 10. Train the Model

From the project root:

    python src/train_model.py

This generates the trained model and evaluation reports.

## 11. Run the Application

    streamlit run app.py

Enter session information and click the prediction button.

## 12. Limitations

- Model performance depends on the training dataset.
- Predictions are estimates, not guarantees.
- Feature availability at prediction time must be verified.
- PageValues must be checked for possible target leakage.
- Further validation is required before business deployment.

## 13. Future Improvements

- Compare additional classification algorithms.
- Tune the prediction threshold using validation data.
- Add model explainability with SHAP.
- Add automated tests and input validation.
- Deploy the application to a hosting platform.
