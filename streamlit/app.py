"""
Fraud Detection Dashboard
--------------------------
Run with: streamlit run app.py

Before running, make sure you've saved these artifacts from your notebook:
    import joblib
    joblib.dump(model, "model.pkl")
    X_test.to_csv("X_test.csv", index=False)
    y_test.to_csv("y_test.csv", index=False)

Place model.pkl, X_test.csv, and y_test.csv in the same folder as this file.
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix

# ----------------------------------------------------------------------
# Page config (must be first Streamlit command)
# ----------------------------------------------------------------------
st.set_page_config(
    page_title="Fraud Detection Dashboard",
    page_icon="🔍",
    layout="wide"
)

# ----------------------------------------------------------------------
# Cached loaders - Streamlit re-runs the whole script on every interaction,
# so @st.cache_resource / @st.cache_data stop it from reloading heavy
# files (model, data) every single time you click something.
# ----------------------------------------------------------------------
@st.cache_resource
def load_model():
    return joblib.load("model.pkl")

@st.cache_data
def load_data():
    X_test = pd.read_csv("X_test.csv")
    y_test = pd.read_csv("y_test.csv").squeeze()  # squeeze turns 1-col df into a Series
    return X_test, y_test

@st.cache_resource
def get_explainer(_model):
    # underscore prefix on _model tells Streamlit's cache not to try
    # hashing the model object (it can't hash sklearn models reliably)
    return shap.TreeExplainer(_model)

model = load_model()
X_test, y_test = load_data()
explainer = get_explainer(model)

# ----------------------------------------------------------------------
# Compute predictions once, reused across pages
# ----------------------------------------------------------------------
y_proba = model.predict_proba(X_test)[:, 1]
y_pred = model.predict(X_test)

results_df = X_test.copy()
results_df["actual_fraud"] = y_test.values
results_df["predicted_fraud"] = y_pred
results_df["fraud_probability"] = y_proba

# ----------------------------------------------------------------------
# Sidebar navigation
# ----------------------------------------------------------------------
st.sidebar.title("🔍 Fraud Detection")
page = st.sidebar.radio(
    "Navigate",
    ["Overview", "Transaction Explorer", "Explain a Transaction", "Global Feature Importance"]
)

# ========================================================================
# PAGE 1: OVERVIEW
# ========================================================================
if page == "Overview":
    st.title("Fraud Detection Overview")

    # --- Top metric cards ---
    col1, col2, col3, col4 = st.columns(4)
    total_txns = len(results_df)
    total_fraud = int(results_df["actual_fraud"].sum())
    fraud_rate = total_fraud / total_txns * 100
    flagged = int(results_df["predicted_fraud"].sum())

    col1.metric("Total Transactions", f"{total_txns:,}")
    col2.metric("Actual Fraud Cases", f"{total_fraud:,}")
    col3.metric("Fraud Rate", f"{fraud_rate:.3f}%")
    col4.metric("Flagged by Model", f"{flagged:,}")

    st.divider()

    # --- Model performance ---
    st.subheader("Model Performance")
    col1, col2 = st.columns([1, 1])

    with col1:
        report = classification_report(y_test, y_pred, output_dict=True)
        report_df = pd.DataFrame(report).transpose().round(4)
        st.dataframe(report_df, use_container_width=True)
        st.metric("ROC-AUC", f"{roc_auc_score(y_test, y_proba):.4f}")

    with col2:
        cm = confusion_matrix(y_test, y_pred)
        fig, ax = plt.subplots(figsize=(4, 3.5))
        ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                         color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Not Fraud", "Fraud"])
        ax.set_yticks([0, 1]); ax.set_yticklabels(["Not Fraud", "Fraud"])
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
        ax.set_title("Confusion Matrix")
        st.pyplot(fig)

    st.divider()

    # --- Fraud amount over time (uses 'step' if present) ---
    if "step" in results_df.columns:
        st.subheader("Fraud Activity Over Time")
        hourly = results_df.groupby(results_df["step"] % 24)["actual_fraud"].sum()
        st.bar_chart(hourly)

# ========================================================================
# PAGE 2: TRANSACTION EXPLORER
# ========================================================================
elif page == "Transaction Explorer":
    st.title("Transaction Explorer")
    st.write("Filter and inspect individual transactions and their risk scores.")

    col1, col2, col3 = st.columns(3)
    min_prob = col1.slider("Minimum fraud probability", 0.0, 1.0, 0.5, 0.01)
    show_only_flagged = col2.checkbox("Show only model-flagged transactions", value=True)
    n_rows = col3.number_input("Rows to display", min_value=10, max_value=500, value=50, step=10)

    filtered = results_df[results_df["fraud_probability"] >= min_prob]
    if show_only_flagged:
        filtered = filtered[filtered["predicted_fraud"] == 1]

    filtered = filtered.sort_values("fraud_probability", ascending=False)

    st.write(f"Showing {min(n_rows, len(filtered))} of {len(filtered):,} matching transactions")
    st.dataframe(
        filtered.head(n_rows).style.background_gradient(subset=["fraud_probability"], cmap="Reds"),
        use_container_width=True
    )

# ========================================================================
# PAGE 3: EXPLAIN A TRANSACTION (SHAP)
# ========================================================================
elif page == "Explain a Transaction":
    st.title("Explain a Transaction")
    st.write("Select a transaction to see exactly which features drove its fraud score.")

    # Let user pick from flagged transactions, or type an index directly
    flagged_idx = results_df[results_df["predicted_fraud"] == 1].index.tolist()

    if not flagged_idx:
        st.warning("No flagged transactions in this test set.")
    else:
        selected_idx = st.selectbox(
            "Choose a flagged transaction (by row index)",
            options=flagged_idx[:200]  # cap dropdown length for usability
        )

        row = results_df.loc[selected_idx]
        st.metric("Fraud Probability", f"{row['fraud_probability']:.2%}")

        col1, col2 = st.columns([1, 1])
        with col1:
            st.write("**Transaction details:**")
            st.dataframe(row[X_test.columns].to_frame(name="Value"))

        with col2:
            st.write("**Why this was flagged:**")
            # Compute SHAP values for just this one row (fast, not the whole dataset)
            single_row = X_test.loc[[selected_idx]]
            shap_vals_single = explainer.shap_values(single_row)

            fig, ax = plt.subplots(figsize=(6, 5))
            shap.plots.waterfall(
                shap.Explanation(
                    values=shap_vals_single[0, :, 1],
                    base_values=explainer.expected_value[1],
                    data=single_row.iloc[0],
                    feature_names=single_row.columns.tolist()
                ),
                show=False
            )
            st.pyplot(fig)

# ========================================================================
# PAGE 4: GLOBAL FEATURE IMPORTANCE
# ========================================================================
elif page == "Global Feature Importance":
    st.title("Global Feature Importance")
    st.write("Which features matter most across all predictions, and in which direction.")

    sample_size = st.slider("Sample size for SHAP (larger = slower)", 100, 2000, 500, 100)
    X_sample = X_test.sample(sample_size, random_state=42)

    with st.spinner("Computing SHAP values..."):
        shap_values_sample = explainer.shap_values(X_sample)

    fig, ax = plt.subplots(figsize=(8, 8))
    shap.summary_plot(shap_values_sample[:, :, 1], X_sample, show=False)
    st.pyplot(fig)

    st.divider()
    st.write("**Random Forest built-in importance (for comparison):**")
    importance = pd.DataFrame({
        "Feature": X_test.columns,
        "Importance": model.feature_importances_
    }).sort_values("Importance", ascending=False)
    st.bar_chart(importance.set_index("Feature"))