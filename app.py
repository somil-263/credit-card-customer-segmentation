import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

st.set_page_config(
    page_title="Credit Card Customer Segmentation",
    page_icon="💳",
    layout="wide"
)

@st.cache_resource
def load_artifacts():
    return joblib.load("segmentation_artifacts.joblib")

artifacts = load_artifacts()
transformer = artifacts["transformer"]
kmeans = artifacts["kmeans"]
pca = artifacts["pca"]
feature_names = artifacts["feature_names"]
medians = artifacts["medians"]
pca_data = artifacts["pca_data"]
clusters = artifacts["clusters"]
var_ratio = artifacts["var_ratio"]

PERSONA_INFO = {
    0: {
        "name": "Cluster 0: Occasional One-Off Shoppers",
        "tag": "Low Activity | 15.4% of Base",
        "behavior": "Low average balance ($651) with infrequent single-ticket purchases ($578) and minimal installment usage.",
        "strategy": "Send seasonal cashback nudges and zero-fee onboarding offers to convert occasional buyers into monthly users."
    },
    1: {
        "name": "Cluster 1: Disciplined EMI Users",
        "tag": "Low Risk | 22.1% of Base",
        "behavior": "Low revolving balance ($297), highest full-payment discipline (32.1%), and high installment frequency (0.68).",
        "strategy": "Partner with electronics and lifestyle merchants for 0%-APR EMI campaigns to safely grow transaction volume."
    },
    2: {
        "name": "Cluster 2: High-Balance Revolvers",
        "tag": "High Interest Revenue | 17.3% of Base",
        "behavior": "Highest average balance ($3,123), heavy cash advances ($2,403), and low full-payment ratio (4.1%).",
        "strategy": "Offer structured balance-transfer plans and automated payment reminders to protect interest yield while preventing default."
    },
    3: {
        "name": "Cluster 3: Cash-Advance Borrowers",
        "tag": "Credit Watch | 27.9% of Base",
        "behavior": "Near-zero retail purchases ($29 avg), heavy cash advances ($1,973), and lowest full-payment rate (4.0%).",
        "strategy": "Flag for credit-risk monitoring and cross-sell lower-APR personal loan conversions to reduce delinquency risk."
    },
    4: {
        "name": "Cluster 4: VIP Prime Spenders",
        "tag": "High LTV | 17.2% of Base",
        "behavior": "Highest purchase spend ($3,127 avg across 41 transactions), $6,535 credit limit, and strong repayment discipline.",
        "strategy": "Retain with premium reward tiers, airport lounge perks, and proactive credit-limit upgrades."
    }
}

# --- Header ---
st.title("💳 Credit Card Customer Segmentation & Behavioral Analytics")
st.markdown(
    "Unsupervised ML pipeline built with **Yeo-Johnson PowerTransformer**, **K-Means++ (`K=5`)**, "
    "and **PCA** across **8,950 active cardholders**."
)

# --- Sidebar Inputs ---
st.sidebar.header("🎛️ Simulate Customer Profile")
st.sidebar.caption("Adjust key spending & credit sliders (other features default to dataset medians).")

user_input = medians.copy()
user_input["BALANCE"] = st.sidebar.slider("Account Balance ($)", 0.0, 15000.0, 1200.0, step=100.0)
user_input["PURCHASES"] = st.sidebar.slider("Total Purchases ($)", 0.0, 20000.0, 1500.0, step=100.0)
user_input["ONEOFF_PURCHASES"] = st.sidebar.slider("One-Off Purchases ($)", 0.0, 15000.0, 900.0, step=100.0)
user_input["INSTALLMENTS_PURCHASES"] = st.sidebar.slider("Installment Purchases ($)", 0.0, 10000.0, 600.0, step=100.0)
user_input["CASH_ADVANCE"] = st.sidebar.slider("Cash Advance ($)", 0.0, 15000.0, 0.0, step=100.0)
user_input["CREDIT_LIMIT"] = st.sidebar.slider("Credit Limit ($)", 500.0, 25000.0, 5000.0, step=250.0)
user_input["PAYMENTS"] = st.sidebar.slider("Total Payments ($)", 0.0, 20000.0, 1600.0, step=100.0)
user_input["PRC_FULL_PAYMENT"] = st.sidebar.slider("Full Payment Ratio (0 to 1)", 0.0, 1.0, 0.25, step=0.05)

with st.sidebar.expander("Advanced Frequency & Transaction Controls"):
    user_input["PURCHASES_FREQUENCY"] = st.slider("Purchases Frequency", 0.0, 1.0, float(medians["PURCHASES_FREQUENCY"]), 0.05)
    user_input["PURCHASES_INSTALLMENTS_FREQUENCY"] = st.slider("Installments Frequency", 0.0, 1.0, float(medians["PURCHASES_INSTALLMENTS_FREQUENCY"]), 0.05)
    user_input["CASH_ADVANCE_FREQUENCY"] = st.slider("Cash Advance Frequency", 0.0, 1.0, float(medians["CASH_ADVANCE_FREQUENCY"]), 0.05)
    user_input["PURCHASES_TRX"] = st.slider("Purchase Transactions", 0, 150, int(medians["PURCHASES_TRX"]), 1)
    user_input["CASH_ADVANCE_TRX"] = st.slider("Cash Advance Transactions", 0, 60, int(medians["CASH_ADVANCE_TRX"]), 1)

# Transform & Predict
input_df = pd.DataFrame([[user_input[col] for col in feature_names]], columns=feature_names)
input_scaled = transformer.transform(input_df)
pred_cluster = int(kmeans.predict(input_scaled)[0])
pred_pca = pca.transform(input_scaled)[0]
persona = PERSONA_INFO[pred_cluster]

# --- Main Tabs ---
tab1, tab2, tab3 = st.tabs(["🎯 Live Segment Predictor", "📊 Cluster Personas & Summary", "⚖️ Model Benchmark"])

with tab1:
    col1, col2 = st.columns([1.1, 1.4])

    with col1:
        st.subheader("Predicted Customer Segment")
        st.success(f"**{persona['name']}**")
        st.caption(persona["tag"])
        st.markdown(f"**Behavioral Profile:** {persona['behavior']}")
        st.info(f"**Recommended Action:** {persona['strategy']}")

        m1, m2 = st.columns(2)
        m1.metric("PCA Coord 1", f"{pred_pca[0]:.2f}")
        m2.metric("PCA Coord 2", f"{pred_pca[1]:.2f}")

    with col2:
        fig, ax = plt.subplots(figsize=(8, 5.5))
        palette = sns.color_palette("tab10", n_colors=5)
        for c_id in range(5):
            mask = (clusters == c_id)
            ax.scatter(
                pca_data[mask, 0], pca_data[mask, 1],
                s=18, alpha=0.45, color=palette[c_id], label=f"Cluster {c_id}"
            )
        ax.scatter(
            pred_pca[0], pred_pca[1],
            s=320, color="gold", edgecolors="black", linewidths=2,
            marker="*", zorder=10, label="Simulated Customer"
        )
        ax.set_title(f"2D PCA Projection ({var_ratio.sum()*100:.2f}% Variance Retained)")
        ax.set_xlabel(f"PC1 ({var_ratio[0]*100:.2f}%)")
        ax.set_ylabel(f"PC2 ({var_ratio[1]*100:.2f}%)")
        ax.legend(loc="best", fontsize=8.5)
        ax.grid(alpha=0.25)
        st.pyplot(fig)

with tab2:
    st.subheader("Segment-Wise Financial Averages (8,950 Customers)")
    st.dataframe(artifacts["summary_table"], use_container_width=True)

with tab3:
    st.subheader("Unsupervised Clustering Algorithm Comparison")
    st.dataframe(artifacts["benchmark_table"], use_container_width=True)
    st.markdown(
        "- **Why K-Means (`K=5`) Won:** Achieved the highest Silhouette Score (**0.2424**) and lowest "
        "Davies-Bouldin Index (**1.4813**), forming balanced, actionable segments compared to Hierarchical "
        "clustering and density-based DBSCAN."
    )
