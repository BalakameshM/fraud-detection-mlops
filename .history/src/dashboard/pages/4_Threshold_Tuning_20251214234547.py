import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

# Import from the utils file in the parent directory
from src.dashboard.utils import load_validation_predictions

st.set_page_config(page_title="Threshold Tuning", layout="wide")
st.title(" Dynamic Threshold Tuning")

# Load real validation data
df = load_validation_predictions()

if df is None:
    st.error(" No validation data found.")
    st.warning(f"Looking for file at: data/processed/val_predictions.parquet")
    st.info("Please run the training pipeline first: python -m src.pipelines.training_pipeline")
    st.stop()

y_true = df["y_true"]
y_proba = df["y_proba"]

# --- Slider ---
col_slider, col_info = st.columns([2, 1])
with col_slider:
    threshold = st.slider("Decision Threshold", 0.0, 1.0, 0.5, 0.01)

# --- Real-time Calculation ---
y_pred = (y_proba >= threshold).astype(int)
cm = confusion_matrix(y_true, y_pred)
tn, fp, fn, tp = cm.ravel()

# Metrics
recall = tp / (tp + fn) if (tp + fn) > 0 else 0
precision = tp / (tp + fp) if (tp + fp) > 0 else 0
fpr = fp / (fp + tn) if (fp + tn) > 0 else 0

# --- Display ---
col1, col2, col3, col4 = st.columns(4)
col1.metric("Recall (Fraud Caught)", f"{recall:.2%}")
col2.metric("Precision (Accuracy)", f"{precision:.2%}")
col3.metric("False Positive Rate", f"{fpr:.2%}")
col4.metric("Predicted Frauds", int(tp + fp))

st.markdown("---")
col_viz1, col_viz2 = st.columns(2)

with col_viz1:
    fig, ax = plt.subplots()
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                xticklabels=["Pred Legit", "Pred Fraud"],
                yticklabels=["Actual Legit", "Actual Fraud"])
    st.pyplot(fig)

with col_viz2:
    st.info(f"""
    **Interpretation:**
    At {threshold} threshold, you catch **{recall:.1%}** of all fraud.
    But you annoy **{fpr:.2%}** of legitimate customers with false alarms.
    """)