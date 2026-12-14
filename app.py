import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
from preprocessing import ChurnFeatureEngineer

st.set_page_config(page_title="Bank Churn Risk Intelligence", layout="wide")
model = joblib.load('churn_model.pkl')
df = pd.read_csv('Churn_Modelling.csv')

st.title("🏦 Bank Customer Churn Risk & Retention Simulator")

st.sidebar.header("Customer Profile & What-If Controls")
geography = st.sidebar.selectbox("Geography", ["France", "Germany", "Spain"])
gender = st.sidebar.selectbox("Gender", ["Male", "Female"])
age = st.sidebar.slider("Age", 18, 92, 42)
credit_score = st.sidebar.slider("Credit Score", 350, 850, 650)
tenure = st.sidebar.slider("Tenure (Years)", 0, 10, 5)
balance = st.sidebar.number_input("Account Balance (€)", 0.0, 250000.0, 75000.0, step=1000.0)
salary = st.sidebar.number_input("Estimated Salary (€)", 10000.0, 200000.0, 80000.0, step=1000.0)

st.sidebar.subheader("Engagement & Product Levers")
num_products = st.sidebar.selectbox("Number of Products", [1, 2, 3, 4], index=0)
has_cr_card = st.sidebar.radio("Has Credit Card?", [1, 0], format_func=lambda x: "Yes" if x == 1 else "No")
is_active = st.sidebar.radio("Is Active Member?", [1, 0], format_func=lambda x: "Active" if x == 1 else "Inactive")
threshold = st.sidebar.slider("Decision Threshold", 0.10, 0.90, 0.50, 0.05)

input_data = pd.DataFrame([{
    'CreditScore': credit_score, 'Geography': geography, 'Gender': gender,
    'Age': age, 'Tenure': tenure, 'Balance': balance,
    'NumOfProducts': num_products, 'HasCrCard': has_cr_card,
    'IsActiveMember': is_active, 'EstimatedSalary': salary
}])

prob = model.predict_proba(input_data)[0][1]
risk_label = "HIGH CHURN RISK" if prob >= threshold else "LOW CHURN RISK"

col1, col2, col3 = st.columns(3)
col1.metric("Churn Probability Score", f"{prob:.1%}")
col2.metric("Risk Classification", risk_label)
col3.metric("Active Decision Threshold", f"{threshold:.0%}")

st.divider()
tab1, tab2 = st.tabs(["📊 Portfolio Risk Distribution", "🔍 Feature Importance & Drivers"])

with tab1:
    all_probs = model.predict_proba(df.drop(columns=['Exited']))[:, 1]
    fig_hist = px.histogram(x=all_probs, nbins=40, labels={'x': 'Predicted Churn Probability', 'y': 'Customer Count'}, title="Customer Risk Score Distribution")
    fig_hist.add_vline(x=prob, line_dash="dash", line_color="red", annotation_text="Current Customer")
    st.plotly_chart(fig_hist, use_container_width=True)

with tab2:
    prep = model.named_steps['prep'].named_steps['preprocessing']
    feature_names = [n.split('__')[-1] for n in prep.get_feature_names_out()]
    importances = model.named_steps['model'].feature_importances_
    imp_df = pd.DataFrame({'Feature': feature_names, 'Importance': importances}).sort_values('Importance', ascending=True)
    fig_imp = px.bar(imp_df.tail(12), x='Importance', y='Feature', orientation='h', title="Top 12 Churn Drivers")
    st.plotly_chart(fig_imp, use_container_width=True)
