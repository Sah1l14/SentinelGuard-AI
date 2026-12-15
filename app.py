
import streamlit as st
import pandas as pd
import joblib
import os

# Page configuration
st.set_page_config(
    page_title="SentinelGuard AI",
    page_icon="🛡️",
    layout="wide"
)

# Load trained model and dataset
MODEL_PATH = "models/fraud_model.pkl"
DATA_PATH = "data/transactions.csv"

st.title("🛡️ SentinelGuard AI")
st.subheader("Banking Fraud Detection & Explainable Risk Scoring")

st.info(
    "This project uses a machine learning model trained on "
    "synthetic transaction data for demonstration purposes."
)

if not os.path.exists(MODEL_PATH):
    st.error("Model not found. Run: python train_model.py")
    st.stop()

model = joblib.load(MODEL_PATH)

if os.path.exists(DATA_PATH):
    data = pd.read_csv(DATA_PATH)

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Transactions", f"{len(data):,}")
    col2.metric("Fraud Transactions", f"{int(data['is_fraud'].sum()):,}")
    col3.metric(
        "Normal Transactions",
        f"{int((data['is_fraud'] == 0).sum()):,}"
    )

    st.divider()
    st.subheader("📊 Transaction Dataset Overview")

    st.write("Fraud vs Normal Transactions")
    st.bar_chart(data["is_fraud"].value_counts().rename(
        index={0: "Normal", 1: "Fraud"}
    ))

    st.subheader("Recent Transaction Records")
    st.dataframe(data.tail(10), use_container_width=True)

st.divider()
st.subheader("🔍 Check a Transaction for Fraud Risk")

with st.form("transaction_form"):
    col1, col2 = st.columns(2)

    with col1:
        amount = st.number_input(
            "Transaction Amount (₹)",
            min_value=1.0,
            value=1500.0,
            step=100.0
        )

        hour = st.slider("Transaction Hour", 0, 23, 14)

        account_age_days = st.number_input(
            "Account Age (Days)",
            min_value=1,
            value=365
        )

    with col2:
        transactions_last_24h = st.number_input(
            "Transactions in Last 24 Hours",
            min_value=0,
            value=3
        )

        international = st.selectbox(
            "International Transaction?",
            ["No", "Yes"]
        )

        unusual_location = st.selectbox(
            "Unusual Location?",
            ["No", "Yes"]
        )

    submitted = st.form_submit_button("Analyze Transaction")

if submitted:
    transaction = pd.DataFrame([{
        "amount": amount,
        "hour": hour,
        "account_age_days": account_age_days,
        "transactions_last_24h": transactions_last_24h,
        "international": 1 if international == "Yes" else 0,
        "unusual_location": 1 if unusual_location == "Yes" else 0
    }])

    prediction = model.predict(transaction)[0]
    probability = model.predict_proba(transaction)[0][1]

    st.divider()
    st.subheader("Analysis Result")

    st.metric("Estimated Fraud Risk", f"{probability * 100:.2f}%")
    st.progress(float(probability))

    if prediction == 1:
        st.error("⚠️ High Risk: This transaction is flagged as potentially fraudulent.")
    else:
        st.success("✅ Lower Risk: This transaction is not flagged by the model.")

    st.caption(
        "This is a model prediction, not a confirmed fraud finding. "
        "The model is trained on synthetic demonstration data."
    )

    st.subheader("🧠 Why Was This Transaction Flagged?")

    risk_factors = []

    if amount > 5000:
        risk_factors.append("High transaction amount (above ₹5,000)")

    if hour <= 5:
        risk_factors.append("Transaction occurred during unusual early hours")

    if transactions_last_24h > 6:
        risk_factors.append("High number of transactions in the last 24 hours")

    if international == "Yes":
        risk_factors.append("International transaction")

    if unusual_location == "Yes":
        risk_factors.append("Transaction from an unusual location")

    if account_age_days < 30:
        risk_factors.append("New account (less than 30 days old)")

    if risk_factors:
        st.warning("Potential risk factors identified:")
        for factor in risk_factors:
            st.write("⚠️", factor)
    else:
        st.success("No risk factors identified by these checks.")

