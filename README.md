# AI-Driven Preventive Mental Health System with Personalized Micro-Intervention Recommendations for University Students

## Overview

This project presents an AI-driven preventive mental health system designed to predict and identify psychological risk levels among university students using Machine Learning and Explainable AI (XAI) techniques.  

The system integrates:
- Binary mental health risk prediction
- Multi-class severity classification
- SHAP-based explainability
- Personalized micro-intervention recommendation engine

The primary goal of this research is to support early identification of mental health risks and provide personalized preventive recommendations for university students.

---

## Research Motivation

Mental health challenges among university students have become increasingly significant due to academic pressure, lifestyle imbalance, stress, anxiety, and social isolation. Traditional mental health support systems often rely on delayed clinical intervention and lack personalized preventive support.

This project addresses these challenges by developing an explainable AI-driven system capable of:
- Early mental health risk screening
- Severity prediction
- Personalized recommendation generation
- Explainable decision support

---

## Key Features

### Binary Mental Health Risk Prediction
Predicts whether a student is:
- At-Risk
- Not-At-Risk

### Multi-Class Severity Classification
Classifies at-risk students into:
- Moderate
- High
- Critical

### Explainable AI Integration
Uses SHAP (SHapley Additive Explanations) to:
- Explain model decisions
- Identify feature importance
- Provide transparent AI outputs

### Personalized Micro-Intervention Engine
Generates personalized recommendations using:
- Model predictions
- SHAP insights
- Rule-based recommendation logic

### Preventive Mental Health Focus
The system is designed for:
- Early detection
- Preventive support
- Student well-being improvement

---

## Technologies Used

### Programming Language
- Python

### Libraries & Frameworks
- Pandas
- NumPy
- Scikit-learn
- SHAP
- Imbalanced-learn (SMOTE)
- Matplotlib
- Seaborn
- Joblib

### Development Environment
- Jupyter Notebook
- VS Code

---

## Dataset

The dataset was collected using Google Forms from university students.

### Data Categories
- Demographic Information
- Lifestyle Behaviors
- Academic Information
- Social Interaction Patterns
- Help-Seeking Behavior
- DASS-21 Questionnaire Responses

### Features Used
- Age
- Gender
- Year of Study
- Sleep Duration
- Meal Regularity
- Screen Time
- Physical Activity
- Social Interaction
- Help-Seeking Behavior
- Preferred Support Method

---

## DASS-21 Labeling Process

The DASS-21 questionnaire was used to generate mental health labels.

### Subscales
- Depression
- Anxiety
- Stress

### Labeling Strategy

#### Binary Classification
- At-Risk
- Not-At-Risk

#### Multi-Class Classification
- Moderate
- High
- Critical

---

## Machine Learning Workflow

### Data Preprocessing
- Missing value handling
- Median imputation
- One-hot encoding
- Feature normalization
- SMOTE balancing

### Model Training
Several machine learning models were evaluated:
- Logistic Regression
- Decision Tree
- Random Forest
- Support Vector Machine (SVM)
- Gradient Boosting

### Model Evaluation Metrics
- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC
- Confusion Matrix

---

## Best Model Results

### Binary Classification
Best Model:
- Logistic Regression

Performance:
- Accuracy: 84%
- Precision: 90%
- Recall: 87.5%
- ROC-AUC: 0.908

### Multi-Class Classification
Best Model:
- Decision Tree

Performance:
- Accuracy: 65.3%
- Macro F1-Score: 0.545

---

## Explainable AI (XAI)

This project uses SHAP to improve transparency and interpretability.

### SHAP Provides
- Global feature importance
- Local prediction explanations
- Personalized risk factor analysis

### Important Features Identified
- Help-Seeking Behavior
- Social Interaction
- Physical Activity
- Sleep Duration
- Lifestyle Factors

---

## Personalized Intervention Engine

The intervention engine combines:
1. Binary prediction outputs
2. Severity classification
3. SHAP explanations
4. Rule-based recommendation logic

### Example Recommendations
- Improve sleep patterns
- Increase physical activity
- Seek counseling support
- Reduce excessive screen time
- Improve social engagement

---

## Project Structure

```text
AI-Driven-Preventive-Mental-Health-System/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│   ├── preprocessing.ipynb
│   ├── model_training.ipynb
│   └── explainability_analysis.ipynb
│
├── models/
│   ├── binary_model.pkl
│   └── multiclass_model.pkl
│
├── engine/
│   ├── intervention_engine.py
│   ├── rules.json
│   └── example_run.py
│
├── results/
│   ├── confusion_matrices/
│   ├── shap_outputs/
│   └── evaluation_metrics/
│
├── figures/
│
├── requirements.txt
├── README.md
└── .gitignore