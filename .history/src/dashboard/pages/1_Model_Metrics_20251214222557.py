import streamlit as st
from dashboard.utils import api_health

st.title(" Model Metrics")

try:
    health = api_health()
    st.success("API is healthy")
    st.json(health)
except Exception as e:
    st.error(f"API not reachable: {e}")

st.markdown("---")

st.subheader("Offline Evaluation Metrics")
st.markdown("""
These metrics come from your **evaluation pipeline**:
- ROC-AUC
- PR-AUC
- Recall @ target threshold
""")

# Placeholder (later load from artifacts / mlflow)
st.metric("ROC-AUC", "0.91")
st.metric("Recall @ 0.8", "0.83")
