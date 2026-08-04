# Logistic Regression From Scratch

Implementation of the Logistic Regression algorithm from scratch using **NumPy** without using machine learning models from libraries such as scikit-learn.

## 📌 Overview

This project implements Logistic Regression from scratch to understand the mathematics behind binary classification.

The implementation includes:

- Feature Standardization
- Bias Term
- Sigmoid Activation Function
- Cross Entropy Loss
- Gradient Descent Optimization
- Binary Classification
- Model Evaluation

The model is trained on the **Breast Cancer Wisconsin Dataset** provided by scikit-learn.

---

## 📂 Dataset

**Breast Cancer Wisconsin Dataset**

- Samples: **569**
- Features: **30**
- Classes:
  - Malignant
  - Benign

Dataset source:

```python
from sklearn.datasets import load_breast_cancer
```

---

## 🚀 Features

- Logistic Regression implemented from scratch
- Vectorized NumPy implementation
- Sigmoid activation function
- Cross Entropy Loss
- Gradient Descent optimization
- Feature Standardization
- Training & Testing evaluation
- Training Loss visualization

---

## 🛠 Technologies

- Python
- NumPy
- Matplotlib
- scikit-learn

---

## 📊 Results

| Metric | Value |
|--------|-------:|
| Training Accuracy | **98.24%** |
| Testing Accuracy | **98.25%** |
| Final Cross Entropy Loss | **0.071989** |

### Training Loss Curve

![Training Loss](logistic_regression_result.png)

---

## ▶️ Run

Clone the repository

```bash
git clone <https://github.com/manoemam555/Logistic-Regression-From-Scratch>
```

Install dependencies

```bash
pip install -r requirements.txt
```

Run the project

```bash
python main.py
```

---

## 📚 What I Learned

- Implementing Logistic Regression from scratch
- Vectorized Gradient Descent using NumPy
- Sigmoid Activation Function
- Cross Entropy Loss
- Binary Classification
- Data Standardization using StandardScaler
- Difference between Perceptron, Adaline, and Logistic Regression

