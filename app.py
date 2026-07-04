import streamlit as st
import joblib
import numpy as np
import pandas as pd

# Load model and scaler
model = joblib.load('fraud_model.pkl')
scaler = joblib.load('scaler.pkl')
df = pd.read_csv('creditcard.csv')

# V1-V28 average values
v_means_normal = df[df['Class']==0][['V1','V2','V3','V4','V5','V6','V7',
    'V8','V9','V10','V11','V12','V13','V14','V15','V16','V17','V18',
    'V19','V20','V21','V22','V23','V24','V25','V26','V27','V28']].mean().values

fraud_samples = df[df['Class']==1].head(3).reset_index(drop=True)
normal_samples = df[df['Class']==0].head(3).reset_index(drop=True)

# Page config
st.set_page_config(page_title="Credit Card Fraud Detection", page_icon="💳", layout="wide")

st.title("💳 Credit Card Fraud Detection System")
st.markdown("**AI-powered real-time fraud detection | HCL Tech Internship Project**")

st.divider()

# Model Stats
col1, col2, col3, col4 = st.columns(4)
col1.metric("Model Accuracy", "99.93%", "Excellent")
col2.metric("AUC Score", "0.969", "Excellent")
col3.metric("Frauds Detected", "80/98", "82% Recall")
col4.metric("Total Transactions", "2,84,807", "Dataset Size")

st.divider()

# Two tabs
tab1, tab2 = st.tabs(["🔍 Manual Check", "📊 Sample Transactions"])

# Tab 1 - Manual Input
with tab1:
    st.subheader("Apni Transaction Check Karo")
    
    col1, col2 = st.columns(2)
    with col1:
        amount = st.number_input("Transaction Amount ($)", min_value=0.0, max_value=25000.0, value=100.0)
    with col2:
        time = st.number_input("Transaction Time (seconds)", min_value=0.0, max_value=172792.0, value=50000.0)
    
    st.info("ℹ️ Note: V1-V28 features dataset average values se liye gaye hain — real bank system mein ye automatically aate hain")
    
    if st.button("🔍 Check Transaction", use_container_width=True, key="manual"):
        scaled_amount = scaler.transform([[amount]])[0][0]
        scaled_time = scaler.transform([[time]])[0][0]
        features = np.append(v_means_normal, [scaled_amount, scaled_time]).reshape(1,-1)
        prediction = model.predict(features)[0]
        probability = model.predict_proba(features)[0][1]
        
        st.divider()
        if prediction == 1:
            st.error(f"🚨 FRAUD DETECTED! Confidence: {probability*100:.1f}%")
        else:
            st.success(f"✅ LEGITIMATE Transaction! Confidence: {(1-probability)*100:.1f}%")

# Tab 2 - Sample Transactions
with tab2:
    st.subheader("Real Dataset Se Sample Test Karo")
    
    option = st.selectbox("Transaction type chuno:",
        ["Normal Transaction (Sample 1)",
         "Normal Transaction (Sample 2)",
         "Normal Transaction (Sample 3)",
         "Fraud Transaction (Sample 1)",
         "Fraud Transaction (Sample 2)",
         "Fraud Transaction (Sample 3)"])
    
    if "Normal" in option:
        idx = ["Normal Transaction (Sample 1)",
               "Normal Transaction (Sample 2)",
               "Normal Transaction (Sample 3)"].index(option)
        sample = normal_samples.iloc[idx]
    else:
        idx = ["Fraud Transaction (Sample 1)",
               "Fraud Transaction (Sample 2)",
               "Fraud Transaction (Sample 3)"].index(option)
        sample = fraud_samples.iloc[idx]
    
    col1, col2 = st.columns(2)
    col1.write(f"**Amount:** ${sample['Amount']:.2f}")
    col2.write(f"**Time:** {sample['Time']:.0f} seconds")
    
    if st.button("🔍 Check Transaction", use_container_width=True, key="sample"):
        v_features = sample[['V1','V2','V3','V4','V5','V6','V7','V8',
                              'V9','V10','V11','V12','V13','V14','V15',
                              'V16','V17','V18','V19','V20','V21','V22',
                              'V23','V24','V25','V26','V27','V28']].values
        scaled_amount = scaler.transform([[sample['Amount']]])[0][0]
        scaled_time = scaler.transform([[sample['Time']]])[0][0]
        final_features = np.append(v_features, [scaled_amount, scaled_time]).reshape(1,-1)
        
        prediction = model.predict(final_features)[0]
        probability = model.predict_proba(final_features)[0][1]
        actual = "FRAUD 🚨" if sample['Class'] == 1 else "NORMAL ✅"
        
        st.divider()
        col1, col2 = st.columns(2)
        with col1:
            if prediction == 1:
                st.error(f"🚨 Model says: FRAUD\nConfidence: {probability*100:.1f}%")
            else:
                st.success(f"✅ Model says: NORMAL\nConfidence: {(1-probability)*100:.1f}%")
        with col2:
            st.info(f"📊 Actual Answer: {actual}")