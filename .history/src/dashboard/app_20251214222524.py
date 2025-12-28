import streamlit as st

st.set_page_config(
    page_title="Fraud Detection MLOps",
    layout="wide"
)

st.title(" Fraud Detection MLOps Dashboard")
st.markdown(
    """
    This dashboard provides:
    -  Model performance metrics  
    -  Fraud scoring interface  
    -  Data / prediction drift monitoring  
    -  Threshold tuning for business trade-offs  
    """
)

st.info("Use the left sidebar to navigate between pages")
