# dashboard/pages/03_drift.py
import streamlit as st
import pandas as pd
from dashboard.utils import load_drift_data

st.title(" Real-time Drift Monitoring")

drift_df, summary = load_drift_data()

if drift_df is None:
    st.warning(" No drift data found. Please run `src/pipelines/monitoring_pipeline.py` first.")
else:
    # 1. High-level Summary
    if summary:
        col1, col2, col3 = st.columns(3)
        col1.metric("Features Checked", summary.get("features_checked"))
        col2.metric("Drifted Features (Alert)", summary.get("alert_count"), delta_color="inverse")
        col3.metric("Avg PSI", f"{summary.get('psi_mean'):.4f}")

    # 2. Detailed Table (Highlighting high PSI)
    st.subheader("Feature Drift Details")
    
    # Color mapping for status
    def highlight_status(val):
        color = 'green' if val == 'ok' else 'orange' if val == 'warn' else 'red'
        return f'color: {color}; font-weight: bold'

    st.dataframe(
        drift_df.style.applymap(highlight_status, subset=['status'])
                .format({"psi": "{:.4f}", "ks": "{:.4f}", "base_mean": "{:.2f}", "curr_mean": "{:.2f}"})
    )

    # 3. Visualization of Top Drifting Features
    st.subheader("Top Drifting Features (PSI)")
    top_drift = drift_df.sort_values("psi", ascending=False).head(10)
    st.bar_chart(top_drift.set_index("feature")["psi"])