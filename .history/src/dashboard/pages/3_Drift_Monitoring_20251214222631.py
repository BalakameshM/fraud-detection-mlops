import streamlit as st
import pandas as pd
import numpy as np

st.title(" Drift Monitoring")

st.markdown("""
Monitoring **feature & prediction drift** over time.
(Production: connect Evidently / custom stats)
""")

# Dummy example
data = pd.DataFrame({
    "feature": ["TransactionAmt", "V14", "V17"],
    "train_mean": [120, -0.2, 0.1],
    "prod_mean": [210, 0.8, 0.4],
})

data["drift"] = abs(data["train_mean"] - data["prod_mean"])

st.dataframe(data)

st.bar_chart(data.set_index("feature")["drift"])
