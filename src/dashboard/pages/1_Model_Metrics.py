import streamlit as st
from dashboard.utils import api_health, load_training_metrics

st.title(" Model Metrics")

# ---------------- API Health ----------------
try:
    health = api_health()
    st.success("API is healthy")
    st.json(health)
except Exception as e:
    st.error(f"API not reachable: {e}")

st.markdown("---")

# ---------------- Offline Metrics ----------------
st.subheader("Offline Evaluation Metrics")

try:
    metrics, threshold = load_training_metrics()

    col1, col2 = st.columns(2)

    with col1:
        st.metric("ROC-AUC", round(metrics["roc_auc"], 4))
        st.metric("PR-AUC", round(metrics["pr_auc"], 4))

    with col2:
        st.metric(
            "Recall @ Threshold",
            round(threshold.get("recall_at", 0.0), 4)
        )
        st.metric(
            "Precision @ Threshold",
            round(threshold.get("precision_at", 0.0), 4)
        )

    st.markdown("### Confusion Matrix")
    st.json(metrics["confusion_matrix"])

    st.caption(f"Used Optuna: {metrics['used_optuna']}")

except Exception as e:
    st.error(f"Metrics not available: {e}")
