# AI Mental Health Prediction Models

## Project Overview
This directory contains trained models for the AI-Driven Preventive Mental Health System for University Students.

## Generated: 2025-12-15 13:51:39

## Directory Structure
```
models/
├── preprocessor.pkl              # Data preprocessing pipeline
├── binary_*.pkl                  # Binary classification models
├── multiclass_*.pkl              # Multi-class classification models
├── binary_complete_pipeline.pkl  # Complete binary pipeline
└── multiclass_complete_pipeline.pkl  # Complete multi-class pipeline
```

## Preprocessor (preprocessor.pkl)
- Handles categorical encoding (OneHotEncoder)
- Handles numerical scaling (StandardScaler)
- Use this to preprocess new data before prediction

## Binary Classification Models
- Target: AtRisk (0 = Not-At-Risk, 1 = At-Risk)
- Best model: Logistic Regression
- Best accuracy: 0.8400

### Available Models:
- Logistic Regression: 0.8400 accuracy
- Random Forest: 0.7700 accuracy
- Support Vector Machine: 0.8100 accuracy
- Decision Tree: 0.7800 accuracy
- Gradient Boosting: 0.7700 accuracy
- Hybrid (LR+SVM): 0.8300 accuracy

## Multi-class Classification Models
- Target: Risk severity (1 = Moderate, 2 = High, 3 = Critical)
- Best model: Decision Tree
- Best accuracy: 0.6528

### Available Models:
- Logistic Regression: 0.6111 accuracy
- Random Forest: 0.6389 accuracy
- Support Vector Machine: 0.6111 accuracy
- Decision Tree: 0.6528 accuracy
- Gradient Boosting: 0.6250 accuracy
- Hybrid (DT+RF): 0.0417 accuracy

## Hybrid Ensembles
- Binary Hybrid: Logistic Regression + SVM (weighted average)
- Multi-class Hybrid: Decision Tree + Random Forest (weighted average)

## How to Use
```python
import joblib

# Load pipeline
pipeline = joblib.load('models/binary_complete_pipeline.pkl')

# Make prediction
prediction = pipeline.predict(new_data)
probabilities = pipeline.predict_proba(new_data)
```

## Performance Summary
See ../results/final_summary.json for complete metrics.