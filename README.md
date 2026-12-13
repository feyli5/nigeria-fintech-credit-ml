# Nigerian FinTech Loan Approval & Credit Risk Predictor (`scikit-learn`)
### 🔗 (https://nigeria-fintech-credit-ml-br3lajqma6k2xsq8zgdrks.streamlit.app/)
A supervised machine learning classification project using **`scikit-learn` (Random Forest)** to predict working-capital loan approvals across major Nigerian digital lending platforms (**OPay EaseMoni**, **PalmPay Flexi Cash**, **OKash**, and **FairMoney**) in **Ado**, **Maraba**, and **Ikeja**.

## Key Results & Insights
* **Model Accuracy:** Achieved **85.40% accuracy** on unseen test loan applications using an ensemble of 100 decision trees (`RandomForestClassifier`).
* **Platform Dynamics:** Modeled wallet turnover bonuses (for OPay and PalmPay merchants) alongside strict default penalties (for OKash short-term borrowers).
* **Explainable AI (Feature Importance):** Extracted and visualized tree feature importances to prove how monthly wallet volume, BVN/NIN verification, and prior default history drive credit decisions.

## Tech Stack
* **Machine Learning:** `scikit-learn` (`RandomForestClassifier`, `train_test_split`, `classification_report`)
* **Data Wrangling & Visualization:** `Pandas`, `NumPy`, `Matplotlib`
