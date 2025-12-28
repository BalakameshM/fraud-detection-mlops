import streamlit as st

st.set_page_config(
    page_title="Fraud Detection Dashboard",
    layout="wide",
)

st.title(" Fraud Detection – MLOps Dashboard")

st.markdown("""
Use the sidebar to explore:
- Model performance
- Fraud scores
- Drift monitoring
- Threshold tuning
""")