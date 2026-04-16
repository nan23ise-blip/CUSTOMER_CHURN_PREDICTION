import shap
import matplotlib.pyplot as plt
import streamlit as st
import pickle
import numpy as np
import streamlit as st
import pandas as pd
df = pd.read_csv("data/churn.csv")

st.set_page_config(page_title="Churn Dashboard", layout="wide")
# Load model and features
model = pickle.load(open("model/churn_model.pkl", "rb"))
features = pickle.load(open("model/features.pkl", "rb"))

st.title("📊 Customer Churn Prediction Dashboard")

st.write("Enter customer details:")

# Input fields
st.title("📊 Customer Churn Prediction Dashboard")

col1, col2, col3 = st.columns(3)

with col1:
    tenure = st.number_input("Tenure (months)", min_value=0)

with col2:
    monthly = st.number_input("Monthly Charges")

with col3:
    total = st.number_input("Total Charges")

st.markdown("---")
st.subheader("📊 Dataset Insights")

col1, col2 = st.columns(2)

with col1:
    st.write("Churn Distribution")
    st.bar_chart(df["Churn"].value_counts())

with col2:
    st.write("Monthly Charges Distribution")
    st.line_chart(df["MonthlyCharges"])

st.markdown("---")

# Predict button
if st.button("Predict"):
    
    # Create input
    data = [0] * len(features)

    for i, col in enumerate(features):
        if col == "tenure":
            data[i] = tenure
        elif col == "MonthlyCharges":
            data[i] = monthly
        elif col == "TotalCharges":
            data[i] = total

    data = np.array(data).reshape(1, -1)

    prediction = model.predict(data)[0]

    # 🧠 SHAP Explanation
    st.subheader("🧠 AI Explanation (Top Factors)")

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(data)

   # Map feature importance
    feature_impact = dict(zip(features, shap_values[0][0]))

# Sort by impact
    sorted_features = sorted(feature_impact.items(), key=lambda x: abs(x[1]), reverse=True)

    for f, val in sorted_features[:5]:
        st.write(f"{f} → impact: {round(val, 3)}")


    # Result
    st.subheader("🎯 Prediction Result")

    if prediction == 1:
        st.markdown("### 🔴 Customer likely to CHURN")
    else:
        st.markdown("### 🟢 Customer will STAY")

    # 📊 Chart
    import matplotlib.pyplot as plt
    st.subheader("📊 Prediction Visualization")

    labels = ["Stay", "Churn"]
    values = [1 - prediction, prediction]

    fig, ax = plt.subplots()
    ax.bar(labels, values)
    st.pyplot(fig)

    # 🧠 Explanation
    st.subheader("🧠 Why this prediction?")

    reasons = []

    if monthly > 70:
        reasons.append("High monthly charges")

    if tenure < 6:
        reasons.append("Low tenure (new customer)")

    if total < 200:
        reasons.append("Low total spending")

    if len(reasons) == 0:
        st.write("No strong risk factors detected")
    else:
        for r in reasons:
            st.write("•", r)

    # 💡 Recommendation
    st.subheader("💡 Recommended Action")

    if prediction == 1:
        if monthly > 70:
            st.info("💰 Offer discount or cheaper plan")
        elif tenure < 6:
            st.info("🎁 Provide onboarding offers")
        else:
            st.info("📞 Improve customer support")
    else:
        st.success("👍 Customer is stable. Maintain service quality.")