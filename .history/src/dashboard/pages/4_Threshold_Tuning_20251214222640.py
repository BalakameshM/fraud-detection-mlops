import streamlit as st
import numpy as np

st.title(" Threshold Tuning")

st.markdown("""
Adjust decision threshold to balance:
- Fraud Recall
- False Positives
""")

threshold = st.slider("Decision Threshold", 0.0, 1.0, 0.8, 0.01)

# Simulated curves
recall = min(1.0, threshold + 0.15)
fpr = max(0.0, 1 - threshold)

st.metric("Estimated Recall", f"{recall:.2f}")
st.metric("Estimated False Positive Rate", f"{fpr:.2f}")

st.info("In production, compute from validation predictions")
