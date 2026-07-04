# 💳 Credit Card Fraud Detection

An AI-powered system that detects credit card fraud in real-time using Machine Learning.

## 📊 Project Overview
This project builds a Machine Learning model that analyzes credit card transactions and predicts whether a transaction is fraudulent or legitimate. The model is trained on real transaction data from European cardholders.

- **Algorithm:** Random Forest Classifier
- **Accuracy:** 99.93%
- **AUC Score:** 0.969
- **Dataset Size:** 2,84,807 transactions
- **Fraud Detected:** 80 out of 98 test frauds

## 🛠️ Tech Stack
- Python 3.13
- Pandas, NumPy
- Scikit-learn
- Matplotlib, Seaborn
- Streamlit
- SMOTE (imbalanced-learn)
- Git & GitHub

## 📁 Dataset
Download the dataset from Kaggle:
https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

## 🚀 How to Run

1. Clone this repository
2. Download dataset from Kaggle and place `creditcard.csv` in the project folder
3. Install dependencies:

4. Run the Jupyter Notebook to train the model:

5. Run the Streamlit app:

## 📈 Model Results
| Metric | Value |
|--------|-------|
| Accuracy | 99.93% |
| AUC Score | 0.969 |
| Fraud Recall | 82% |
| Fraud Precision | 82% |
| False Negatives | 18 |

## 🔍 Key Findings
- Dataset was highly imbalanced — only 0.17% fraud transactions
- Used SMOTE technique to balance the dataset
- V14, V10, V4 are the most important features for fraud detection
- Threshold tuning improved fraud recall from 82% to 89%

## 👨‍💻 Author
**Kushagra Kansal**
