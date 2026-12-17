import streamlit as st
import numpy as np
import pandas as pd
from datetime import datetime
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(page_title="Nigerian FinTech Loan Predictor", page_icon="💳", layout="centered")

st.title("💳 Nigerian FinTech Loan Decision & Explainability Engine")
st.write("Test working-capital loan eligibility and generate **audit-ready reason codes** for **OPay**, **PalmPay**, **OKash**, and **FairMoney** merchants.")

# 1. Train the Random Forest model cleanly in the background
@st.cache_resource
def train_model():
    np.random.seed(42)
    n = 2500
    lending_app = np.random.choice(
        ("OPay_EaseMoni", "PalmPay_FlexiCash", "OKash", "FairMoney"),
        size=n, p=(0.35, 0.30, 0.20, 0.15)
    )
    hub_location = np.random.choice(("Ado", "Maraba", "Ikeja"), size=n, p=(0.35, 0.40, 0.25))
    monthly_vol = np.round(np.random.lognormal(mean=13.8, sigma=0.8, size=n), -3)
    months_active = np.random.randint(1, 48, size=n)
    defaults = np.random.choice((0, 1, 2), size=n, p=(0.76, 0.19, 0.05))
    bvn_verified = np.random.choice((0, 1), size=n, p=(0.10, 0.90))

    app_bonus = np.select(
        (
            (lending_app == "OPay_EaseMoni") & (monthly_vol > 1000000),
            (lending_app == "PalmPay_FlexiCash") & (monthly_vol > 800000),
            (lending_app == "OKash") & (defaults == 0)
        ),
        (1.8, 1.5, 1.2), default=0.0
    )

    score = (
        (monthly_vol > 900000).astype(int) * 2.0
        + (months_active >= 6).astype(int) * 1.5
        + (bvn_verified == 1).astype(int) * 2.5
        - (defaults * 3.2) + app_bonus + np.random.normal(0, 0.7, size=n)
    )
    df = pd.DataFrame({
        "Lending_App": lending_app,
        "Hub_Location": hub_location,
        "Monthly_Wallet_Volume_NGN": monthly_vol,
        "Months_Active_On_App": months_active,
        "Previous_Defaults": defaults,
        "BVN_NIN_Verified": bvn_verified
    })
    X = pd.get_dummies(df, drop_first=True)
    y = (score >= 4.2).astype(int)
    clf = RandomForestClassifier(n_estimators=100, random_state=42).fit(X, y)
    return clf, X.columns

model, feature_cols = train_model()

# Helper: Generate Plain-English Reason Codes & Counterfactuals
def generate_explanations(app_choice, vol, months, defaults, bvn_verified, pred):
    positive_factors = []
    negative_factors = []
    recommendations = []

    # 1. BVN / NIN Check
    if bvn_verified == 1:
        positive_factors.append("**KYC Verified:** Active BVN & NIN verification meets regulatory tier requirements.")
    else:
        negative_factors.append("**Missing KYC:** Unverified BVN/NIN heavily penalizes creditworthiness.")
        recommendations.append("Complete BVN and NIN linkage before re-applying.")

    # 2. Default History Check
    if defaults == 0:
        positive_factors.append("**Clean Repayment Record:** Zero prior defaults on digital credit bureaus.")
    else:
        negative_factors.append(f"**Adverse Credit History:** {defaults} prior loan default(s) recorded.")
        recommendations.append("Clear outstanding overdue balances and maintain 3 months of clean wallet activity.")

    # 3. Monthly Turnover Check
    if vol >= 900000:
        positive_factors.append(f"**Strong Cash Flow:** Monthly POS/wallet turnover of ₦{vol:,.0f} exceeds the ₦900,000 threshold.")
    else:
        gap = 900000 - vol
        negative_factors.append(f"**Low Transaction Volume:** Monthly turnover (₦{vol:,.0f}) is below the ₦900,000 benchmark.")
        recommendations.append(f"Increase monthly POS/wallet inflows by at least ₦{gap:,.0f} to qualify for higher tier scoring.")

    # 4. Platform Tenure Check
    if months >= 6:
        positive_factors.append(f"**Established Tenure:** {months} months of active transaction history on {app_choice}.")
    else:
        months_needed = 6 - months
        negative_factors.append(f"**Short Account History:** Only {months} month(s) active (minimum 6 months preferred).")
        recommendations.append(f"Continue transacting consistently for {months_needed} more month(s).")

    return positive_factors, negative_factors, recommendations

# 2. Interactive User Inputs
st.subheader("1. Applicant / POS Merchant Profile")
col1, col2 = st.columns(2)

with col1:
    app_choice = st.selectbox("FinTech Platform", ("OPay_EaseMoni", "PalmPay_FlexiCash", "OKash", "FairMoney"))
    hub_choice = st.selectbox("Business Hub", ("Ado", "Maraba", "Ikeja"))
    bvn_choice = st.radio("BVN & NIN Verified?", ("Yes", "No"), horizontal=True)

with col2:
    vol_input = st.slider("Monthly Wallet / POS Turnover (₦)", 100000, 5000000, 1500000, step=100000)
    months_input = st.slider("Months Active on App", 1, 48, 12)
    defaults_input = st.selectbox("Previous Loan Defaults", (0, 1, 2))

# 3. Live Prediction & Explainability Output
if st.button("Run Credit Assessment 🚀", use_container_width=True):
    bvn_num = 1 if bvn_choice == "Yes" else 0
    user_df = pd.DataFrame({
        "Lending_App": (app_choice,),
        "Hub_Location": (hub_choice,),
        "Monthly_Wallet_Volume_NGN": (vol_input,),
        "Months_Active_On_App": (months_input,),
        "Previous_Defaults": (defaults_input,),
        "BVN_NIN_Verified": (bvn_num,)
    })
    user_encoded = pd.get_dummies(user_df).reindex(columns=feature_cols, fill_value=0)
    pred = model.predict(user_encoded)[0]
    prob = model.predict_proba(user_encoded)[0][pred] * 100

    st.divider()
    st.subheader("2. Credit Decision & Explainability Report")

    # Decision Banner
    if pred == 1:
        st.success(f"### DECISION: APPROVED ✅  |  Model Confidence: {prob:.1f}%")
    else:
        st.error(f"### DECISION: DECLINED ❌  |  Model Confidence: {prob:.1f}%")

    # Generate Reason Codes
    pos_reasons, neg_reasons, recs = generate_explanations(
        app_choice, vol_input, months_input, defaults_input, bvn_num, pred
    )

    r_col1, r_col2 = st.columns(2)
    with r_col1:
        st.markdown("#### ✅ Supporting Factors")
        if pos_reasons:
            for r in pos_reasons:
                st.markdown(f"- {r}")
        else:
            st.caption("No strong positive risk indicators found.")

    with r_col2:
        st.markdown("#### ⚠️ Risk / Adverse Factors")
        if neg_reasons:
            for r in neg_reasons:
                st.markdown(f"- {r}")
        else:
            st.caption("No adverse risk flags detected.")

    # Actionable Counterfactuals (Especially useful when Declined)
    if pred == 0 and recs:
        st.warning("#### 💡 Path to Approval (Loan Officer Guidance)\n" + "\n".join([f"- {item}" for item in recs]))

    # Global Model Feature Importance Chart
    with st.expander("📊 View Global Model Feature Weights (Random Forest)"):
        importances = pd.Series(model.feature_importances_, index=feature_cols).sort_values(ascending=True)
        st.bar_chart(importances)

    # Compliance / Audit Summary for MFBs
    with st.expander("📋 Copyable Compliance & Audit Summary (CBN / Internal Log)"):
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        decision_str = "APPROVED" if pred == 1 else "DECLINED"
        reasons_plain = [r.replace("**", "") for r in (neg_reasons if pred == 0 else pos_reasons)]
        audit_text = (
            f"CREDIT DECISION AUDIT LOG\n"
            f"Timestamp: {timestamp}\n"
            f"Platform / Hub: {app_choice} ({hub_choice})\n"
            f"Monthly Turnover: NGN {vol_input:,.2f} | Tenure: {months_input} mos | Defaults: {defaults_input} | BVN/NIN: {bvn_choice}\n"
            f"Decision: {decision_str} (Confidence: {prob:.1f}%)\n"
            f"Key Reason Codes:\n" + "\n".join([f"  * {line}" for line in reasons_plain])
        )
        st.code(audit_text, language="text")
