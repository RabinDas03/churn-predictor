# 📊 Customer Churn Risk Predictor

An end-to-end Machine Learning web application that predicts whether a telecom customer is likely to cancel their subscription, built with **scikit-learn** and **Streamlit**.

## 🚀 Features
- **Automated Preprocessing Pipeline:** Uses `ColumnTransformer`, `StandardScaler`, and `OneHotEncoder` to cleanly process numerical and categorical customer attributes without data leakage.
- **Imbalanced Classification:** Trained a `RandomForestClassifier` with balanced class weights on the Telco Customer Churn dataset (~7,032 records).
- **Interactive Web UI:** Real-time churn probability calculator built with Streamlit.

## 🛠️ Tech Stack
- **Language:** Python
- **ML & Data:** scikit-learn, pandas, joblib
- **Frontend:** Streamlit

## 💻 Run Locally
```bash
git clone [https://github.com/RabinDas03/churn-predictor.git](https://github.com/RabinDas03/churn-predictor.git)
cd churn-predictor
python -m venv venv
.\venv\Scripts\Activate
pip install -r requirements.txt
python train.py
streamlit run app.py