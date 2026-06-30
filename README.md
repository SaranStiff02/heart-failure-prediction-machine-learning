# heart-failure-prediction-machine-learning
<h1 align="center">❤️ Heart Failure Prediction using Machine Learning</h1>

<p align="center">
  A machine learning classification project to predict heart failure mortality risk using clinical patient records.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white">
  <img src="https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white">
  <img src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white">
  <img src="https://img.shields.io/badge/Scikit--Learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white">
  <img src="https://img.shields.io/badge/Imbalanced--Learn-blue?style=for-the-badge">
  <img src="https://img.shields.io/badge/Jupyter_Notebook-F37626?style=for-the-badge&logo=jupyter&logoColor=white">
</p>

---

## 📌 Project Overview

This project uses machine learning to predict heart failure death events using patient clinical records.

The workflow includes data exploration, missing value checking, duplicate checking, correlation analysis, data visualization, feature scaling, SMOTE balancing, model comparison, feature importance analysis, hyperparameter tuning using GridSearchCV, and final model evaluation.

The final selected model is a tuned **Decision Tree Classifier**.

---

## 🎯 Business Problem

Heart failure is a serious medical condition where early risk identification can support better clinical monitoring and preventive care.

This project demonstrates how machine learning can be used as an educational healthcare analytics prototype to classify patient mortality risk based on clinical measurements.

---

## 📊 Dataset Information

The dataset used is:

```text
heart_failure_clinical_records_dataset.csv
```

The dataset contains:

```text
299 rows
13 columns
```

### Target Variable

| Target      | Description                                                    |
| ----------- | -------------------------------------------------------------- |
| DEATH_EVENT | Indicates whether the patient died during the follow-up period |

### Main Features

| Feature                  | Description                                               |
| ------------------------ | --------------------------------------------------------- |
| age                      | Patient age                                               |
| anaemia                  | Whether the patient has anaemia                           |
| creatinine_phosphokinase | Level of creatinine phosphokinase enzyme                  |
| diabetes                 | Whether the patient has diabetes                          |
| ejection_fraction        | Percentage of blood leaving the heart at each contraction |
| high_blood_pressure      | Whether the patient has high blood pressure               |
| platelets                | Platelet count in the blood                               |
| serum_creatinine         | Serum creatinine level                                    |
| serum_sodium             | Serum sodium level                                        |
| sex                      | Patient gender                                            |
| smoking                  | Whether the patient smokes                                |
| time                     | Follow-up period                                          |
| DEATH_EVENT              | Target variable                                           |

---

## 🛠️ Tools and Libraries Used

| Tool / Library   | Purpose                                       |
| ---------------- | --------------------------------------------- |
| Python           | Machine learning programming                  |
| Pandas           | Data loading and manipulation                 |
| NumPy            | Numerical operations                          |
| Matplotlib       | Data visualization                            |
| Seaborn          | Statistical visualization                     |
| Scikit-learn     | Model building, preprocessing, and evaluation |
| Imbalanced-learn | SMOTE oversampling                            |
| Jupyter Notebook | Interactive development environment           |

---

## ✅ Project Workflow

* ✅ Imported Python libraries
* ✅ Loaded the heart failure clinical records dataset
* ✅ Explored dataset using `head()`, `shape`, `info()`, and `describe()`
* ✅ Checked missing values
* ✅ Checked duplicate records
* ✅ Created correlation heatmap
* ✅ Created visualizations for age, gender, and death event distribution
* ✅ Created age groups and calculated death rate by age group
* ✅ Split dataset into features and target variable
* ✅ Applied StandardScaler
* ✅ Applied SMOTE to handle class imbalance
* ✅ Built Logistic Regression baseline model
* ✅ Compared multiple machine learning models using cross-validation
* ✅ Analysed Decision Tree feature importance
* ✅ Tuned Decision Tree hyperparameters using GridSearchCV
* ✅ Selected important features
* ✅ Trained final tuned Decision Tree model
* ✅ Evaluated model using precision, recall, F1-score, and accuracy

---

## 📈 Exploratory Data Analysis

The notebook includes:

* 🔥 Correlation heatmap
* 📦 Age comparison by death event
* 🥧 Gender distribution pie chart
* 📈 Death rate by age group
* 📊 Death event count plot
* 📦 Cross-validation score comparison
* 📊 Feature importance analysis

---

## 🤖 Models Compared

The following models were compared using cross-validation:

| Model               | Cross-Validation Score |
| ------------------- | ---------------------- |
| Decision Tree       | 0.824                  |
| Random Forest       | 0.915                  |
| SVM                 | 0.868                  |
| KNN                 | 0.818                  |
| Logistic Regression | 0.824                  |
| Gradient Boosting   | 0.877                  |

Random Forest achieved the highest cross-validation score during model comparison.

However, the tuned Decision Tree was used as the final model because it provides better interpretability through feature importance and decision-based logic, which is useful for an educational healthcare machine learning project.

---

## 🌲 Final Model

The final selected model was a tuned **Decision Tree Classifier**.

### Best GridSearchCV Parameters

```python
{
    "max_depth": 10,
    "min_samples_leaf": 2,
    "min_samples_split": 5
}
```

### Final Model

```python
DecisionTreeClassifier(
    max_depth=10,
    min_samples_leaf=2,
    min_samples_split=5
)
```

---

## 📊 Final Model Performance

The final tuned Decision Tree model achieved:

| Metric            | Score |
| ----------------- | ----- |
| Accuracy          | 0.79  |
| Weighted F1 Score | 0.80  |
| Macro F1 Score    | 0.76  |
| Class 0 Recall    | 0.75  |
| Class 1 Recall    | 0.89  |

### Classification Report

```text
              precision    recall  f1-score   support

           0       0.96      0.75      0.84        61
           1       0.53      0.89      0.67        19

    accuracy                           0.79        80
   macro avg       0.74      0.82      0.76        80
weighted avg       0.86      0.79      0.80        80
```

---

## 🔍 Feature Importance

The Decision Tree model identified the most important features as:

| Feature                  | Importance |
| ------------------------ | ---------- |
| time                     | 0.416      |
| serum_creatinine         | 0.279      |
| ejection_fraction        | 0.086      |
| age                      | 0.076      |
| creatinine_phosphokinase | 0.067      |
| platelets                | 0.020      |
| diabetes                 | 0.019      |
| serum_sodium             | 0.019      |
| sex                      | 0.009      |
| anaemia                  | 0.008      |

The most influential features were **time**, **serum_creatinine**, **ejection_fraction**, and **age**.

---

## 🔍 Key Observations

* The dataset contains 299 clinical patient records and 13 columns.
* No missing values were found in the dataset.
* The target variable was imbalanced, so SMOTE was applied.
* Several models were compared using cross-validation.
* Random Forest produced the highest cross-validation score during comparison.
* Decision Tree was tuned using GridSearchCV and selected as the final interpretable model.
* Feature importance showed that time, serum creatinine, ejection fraction, and age were key predictors.
* The final tuned Decision Tree achieved 79% accuracy and strong recall for the death event class.
* The model performed better at identifying death event cases than non-death event cases based on recall.

---

## 💼 Business Use Case

This project can be used as a healthcare machine learning prototype for:

* 🏥 Patient risk classification
* ❤️ Heart failure mortality risk prediction
* 📊 Healthcare data analysis
* 🧑‍⚕️ Clinical decision-support research
* 📈 Medical machine learning portfolio demonstration
* ⚕️ Early risk screening prototype

The project shows how structured clinical data can be prepared, balanced, modelled, and evaluated for binary classification.

---

## 📁 Folder Structure

```text
heart-failure-prediction-machine-learning/
│
├── README.md
├── notebook/
│   └── heart_failure_prediction_ml.ipynb
│
├── data/
│   └── heart_failure_clinical_records_dataset.csv
│
├── images/
│   ├── correlation-heatmap.png
│   ├── model-comparison.png
│   ├── feature-importance.png
│   └── confusion-matrix.png
│
└── docs/
    └── model-insights.md
```

---

## 📂 Project Files

The main notebook is available in the `notebook/` folder:

```text
notebook/heart_failure_prediction_ml.ipynb
```

The dataset should be stored in the `data/` folder:

```text
data/heart_failure_clinical_records_dataset.csv
```

---

## 🎯 What I Learned

* ✅ Loading and exploring healthcare datasets
* ✅ Checking missing values and duplicate records
* ✅ Creating correlation heatmaps
* ✅ Building visualizations using Matplotlib and Seaborn
* ✅ Creating age groups using `pd.cut()`
* ✅ Splitting features and target variables
* ✅ Scaling features using StandardScaler
* ✅ Handling class imbalance using SMOTE
* ✅ Comparing multiple ML models using cross-validation
* ✅ Analysing feature importance
* ✅ Tuning models using GridSearchCV
* ✅ Evaluating classification models using precision, recall, F1-score, and accuracy
* ✅ Preparing a healthcare ML project for GitHub portfolio

---

## 🔮 Future Improvements

* 🔲 Use stratified train-test split
* 🔲 Add confusion matrix heatmap
* 🔲 Add ROC-AUC score and ROC curve
* 🔲 Add Random Forest as the final model since it achieved the best cross-validation score
* 🔲 Add XGBoost model comparison
* 🔲 Add SHAP explainability
* 🔲 Improve handling of possible leakage from the `time` column
* 🔲 Build a Streamlit prediction app
* 🔲 Deploy the model as a healthcare risk prediction demo

---

## 👨‍💻 Author

**Saran Kumar Krishnan**

<p>
  <img src="https://img.shields.io/badge/GitHub-SaranStiff02-black?style=for-the-badge&logo=github">
  <img src="https://img.shields.io/badge/Project-Healthcare_ML-green?style=for-the-badge">
  <img src="https://img.shields.io/badge/Status-Completed-brightgreen?style=for-the-badge">
</p>
