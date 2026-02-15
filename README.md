

# 🚢 Titanic Survival Prediction using Logistic Regression

## 📌 Project Overview

This project builds a **Logistic Regression model** to predict passenger survival on the Titanic dataset.

The goal is to:

* Apply proper preprocessing
* Handle missing values
* Address class imbalance
* Interpret model coefficients
* Evaluate performance using ROC-AUC

This project focuses on **understanding the mathematics and interpretation behind Logistic Regression**, not just using it as a black box.

---

# 📊 Dataset

Dataset: Kaggle Titanic `train.csv`

Features include:

* Passenger class (Pclass)
* Sex
* Age
* Fare
* Number of siblings/spouses (SibSp)
* Number of parents/children (Parch)
* Port of embarkation (Embarked)

Target:


Survived
0 → Did not survive
1 → Survived


---

# ⚙️ Preprocessing Steps

1. Dropped irrelevant columns:

   * Name
   * Ticket
   * Cabin
   * PassengerId

2. Handled missing values:

   * Age → filled with median
   * Embarked → filled with mode

3. Encoded categorical variables using one-hot encoding.

4. Standardized numerical features using `StandardScaler`.

5. Used stratified train-test split (80-20).

---

# 🧠 Model

Model used:

LogisticRegression( max_iter=5000)


Why class_weight='balanced'?

The Titanic dataset is slightly imbalanced (more deaths than survivors).
This prevents the model from being biased toward the majority class.

---

# 📈 Results

### 🔹 Accuracy: **80%**

### 🔹 Classification Report

| Class        | Precision | Recall | F1-score |
| ------------ | --------- | ------ | -------- |
| 0 (Died)     | 0.86      | 0.82   | 0.84     |
| 1 (Survived) | 0.73      | 0.78   | 0.76     |

### 🔹 ROC-AUC Score


AUC = 0.84


This means:

> The model has an 84% probability of ranking a randomly chosen survivor higher than a non-survivor.

---

# 📊 ROC Curve

The ROC curve demonstrates strong separability between classes, significantly above random baseline.

---

# 🔍 Model Interpretation

Logistic regression provides interpretable coefficients:

Most influential features:

* **Sex_male** → Strong negative effect
* **Pclass** → Lower class decreases survival
* **Age** → Older passengers less likely to survive
* **Fare** → Higher fare increases survival

This aligns with historical context:

* Women and children were prioritized.
* Higher-class passengers had better access to lifeboats.

---

# 🧮 Mathematical Foundation

Logistic regression models:

[
P(y=1|x) = \sigma(w^Tx)
]

where:

[
\sigma(z) = \frac{1}{1 + e^{-z}}
]

Parameters are estimated using:

* Maximum Likelihood Estimation
* Cross-entropy loss
* Gradient-based optimization

---

# 🚀 Key Learnings

* Importance of avoiding data leakage
* Handling missing values correctly
* Why accuracy alone is misleading
* Role of ROC-AUC in classification
* Interpreting coefficients in logistic regression
* Handling class imbalance

---

# 🛠 Technologies Used

* Python
* NumPy
* Pandas
* Scikit-learn
* Matplotlib

---

# 📂 Project Structure


titanic-logistic-regression/
│
├── logistic.py
├── train.csv
├── README.md


---

# 🏆 Resume Description (Short Version)

> Built an interpretable logistic regression model to predict Titanic passenger survival, achieving 80% accuracy and 0.84 ROC-AUC, with detailed coefficient analysis and proper handling of class imbalance.

