import streamlit as st
from dashboard.utils import predict_single

st.title(" Fraud Scoring")

st.subheader("Single Transaction")

amt = st.number_input("Transaction Amount", min_value=0.0, value=250.0)
product = st.selectbox("ProductCD", ["W", "C", "H", "S", "R"])

row = {
    "TransactionAmt": amt,
    "ProductCD": product
}

if st.button("Predict Fraud"):
    try:
        result = predict_single(row)
        st.success("Prediction successful")
        st.json(result)
    except Exception as e:
        st.error(str(e))
