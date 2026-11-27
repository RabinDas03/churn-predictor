import joblib
import pandas as pd
import streamlit as st

# 1. Page configuration
st.set_page_config(
    page_title="Customer Churn Predictor", page_icon="📊", layout="centered"
)


# 2. Load the saved model pipeline (cached so it loads once)
@st.cache_resource
def load_model():
    return joblib.load("customer_churn_model.pkl")


model = load_model()

# 3. App Header
st.title("📊 Customer Churn Risk Predictor")
st.write(
    "Enter customer account details below to predict whether they are likely to cancel their subscription."
)

st.divider()

# 4. User Input Form (organized into two clean columns)
col1, col2 = st.columns(2)

with col1:
    tenure = st.slider("Tenure (Months with Company)", 0, 72, 12)
    monthly_charges = st.number_input(
        "Monthly Charges ($)", min_value=18.0, max_value=120.0, value=70.0
    )
    contract = st.selectbox(
        "Contract Type", ["Month-to-month", "One year", "Two year"]
    )
    internet_service = st.selectbox(
        "Internet Service", ["Fiber optic", "DSL", "No"]
    )

with col2:
    payment_method = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)",
        ],
    )
    tech_support = st.selectbox(
        "Tech Support", ["No", "Yes", "No internet service"]
    )
    online_security = st.selectbox(
        "Online Security", ["No", "Yes", "No internet service"]
    )
    paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])

# Automatically estimate TotalCharges from tenure * monthly_charges
total_charges = float(tenure * monthly_charges)

# 5. Build the complete 19-column DataFrame expected by the pipeline
input_data = pd.DataFrame([
    {
        "gender": "Male",
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "tenure": tenure,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": tech_support,
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
    }
])

st.divider()

# 6. Predict Button & Output Display
if st.button("Predict Churn Risk", type="primary", use_container_width=True):
    prediction = model.predict(input_data)[0]
    churn_prob = model.predict_proba(input_data)[0][1]

    st.subheader("Prediction Result")
    st.progress(float(churn_prob))

    if prediction == 1:
        st.error(
            f"⚠️ **High Churn Risk ({churn_prob * 100:.1f}%)** — This customer is likely to leave. Consider offering a retention discount or annual contract upgrade."
        )
    else:
        st.success(
            f"✅ **Low Churn Risk ({churn_prob * 100:.1f}%)** — This customer is likely to stay."
        )