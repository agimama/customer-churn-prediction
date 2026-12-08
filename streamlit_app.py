from math import isfinite
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


@st.cache_resource
def load_model():
    return joblib.load(Path(__file__).resolve().parent / "churn.joblib")


st.set_page_config(page_title="Customer Churn Prediction", layout="centered")
st.title("Customer Churn Prediction")
st.write("Enter three details to see how likely a customer is to leave.")

bundle = load_model()
with st.form("customer_details"):
    tenure = st.number_input("Months as a customer", min_value=0, value=None, step=1)
    contract = st.selectbox("Contract type", bundle["contract_categories"])
    monthly_charges = st.number_input(
        "Monthly bill ($)", min_value=0.0, value=None, step=0.01, format="%.2f"
    )
    submitted = st.form_submit_button("Predict", type="primary")

if submitted:
    if (
        tenure is None
        or tenure < 0
        or monthly_charges is None
        or not isfinite(monthly_charges)
        or monthly_charges < 0
    ):
        st.error("Enter the number of months and the monthly bill. Use a whole number for months. Both can be zero or more.")
    else:
        customer = pd.DataFrame(
            [{"tenure": tenure, "Contract": contract, "MonthlyCharges": monthly_charges}],
            columns=bundle["features"],
        )
        pipeline = bundle["pipeline"]
        positive_index = list(pipeline.classes_).index(bundle["positive_class"])
        probability = pipeline.predict_proba(customer)[0, positive_index]
        threshold = bundle["threshold"]
        likely_to_leave = probability >= threshold
        st.subheader("Likely to leave" if likely_to_leave else "Likely to stay")
        st.metric("Estimated chance of leaving", f"{probability:.1%}")
        st.caption(f"The app shows “Likely to leave” when the estimate is {threshold:.1%} or higher.")
