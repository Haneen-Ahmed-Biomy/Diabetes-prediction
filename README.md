# Diabetes Prediction Machine Learning Pipeline

This repository contains a Jupyter Notebook (`fINAL (4).ipynb`) that implements a machine learning pipeline to predict diabetes outcomes based on medical diagnostic measurements. 

## Project Overview

The goal of this project is to build robust classification models to identify diabetes. The pipeline includes extensive data preprocessing, class imbalance handling, and cross-validated threshold optimization to heavily favor recall in medical diagnoses.

---

## Dataset Features

The model utilizes the `diabetes.csv` dataset, which includes the following medical predictors:
* **Pregnancies**: Number of times pregnant.
* **Glucose**: Plasma glucose concentration.
* **BloodPressure**: Diastolic blood pressure.
* **SkinThickness**: Triceps skinfold thickness.
* **Insulin**: 2-Hour serum insulin.
* **BMI**: Body mass index.
* **DiabetesPedigreeFunction**: Diabetes pedigree function.
* **Age**: Age in years.
* **Outcome**: Class variable (0 or 1) representing the absence or presence of diabetes.

---

## Data Preprocessing

To ensure high data quality before modeling, the following preprocessing steps are applied:
* Zero values in `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, and `BMI` are recognized as missing data and replaced with `NaN`.
* Missing values in `Glucose` and `BloodPressure` are imputed using the mean.
* Missing values in `SkinThickness`, `Insulin`, and `BMI` are imputed using the median.
* The dataset is split into 80% training data and 20% testing data using stratified sampling.
* The Synthetic Minority Over-sampling Technique (SMOTE) is applied to the training set to address class imbalance.
* Features are standardized using `StandardScaler` for distance-based algorithms.

---

## Modeling and Optimization

The notebook trains and evaluates three base classifiers:
* **Logistic Regression**: Configured with class weights to heavily penalize false negatives.
* **Support Vector Machine (SVM)**: Utilizes a calibrated classifier CV with a sigmoid method for stable probability outputs.
* **Random Forest Classifier**: Trained with 400 estimators and a balanced subsample class weight.

A custom threshold selection function is implemented to maximize the F-beta score (specifically F3), prioritizing recall to minimize missed diabetes diagnoses.

---

## Evaluation Metrics

The optimized models achieve the following performance on the test set, with a clear trade-off optimizing for high recall:

| Model | Optimized Threshold (F3) | Test Accuracy | Test Precision | Test Recall | Test F1 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **SVM** | 0.107 | 0.617 | 0.477 | 0.981 | 0.642 |
| **Logistic Regression** | 0.401 | 0.636 | 0.491 | 0.963 | 0.650 |
| **Random Forest** | 0.188 | 0.675 | 0.520 | 0.944 | 0.671 |

---

## Technologies Used

* **Python**: Core programming language.
* **Pandas & NumPy**: Data manipulation and numerical operations.
* **Matplotlib**: Data visualization and distribution plotting.
* **Scikit-Learn**: Machine learning modeling, preprocessing, and evaluation.
* **Imbalanced-Learn**: SMOTE implementation for oversampling.

---

## How to Run

1. Ensure you have all required dependencies installed (`pandas`, `numpy`, `matplotlib`, `scikit-learn`, `imbalanced-learn`).
2. Update the `diabetes.csv` file path in the notebook to match your local directory structure.
3. Execute the cells sequentially to reproduce the preprocessing, model training, and evaluation results.