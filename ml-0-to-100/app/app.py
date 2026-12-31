"""A small web page for the churn model.

Start it with:  streamlit run app.py
"""

import streamlit as st

from predict import NO_INTERNET, load_package, predict

st.set_page_config(page_title="Churn check")


@st.cache_resource
def get_package():
    return load_package()


st.title("Will this customer leave?")
st.write("Practice app from ML 0 to 100. The phone company and its customers are invented.")

try:
    package = get_package()
except FileNotFoundError as problem:
    st.error(str(problem))
    st.stop()

choices = package["choices"]

tenure = st.number_input("Months with the company", min_value=0, max_value=600, value=5)
charges = st.number_input("Monthly charges ($)", min_value=0.0, max_value=1000.0, value=70.0, step=1.0)
contract = st.selectbox("Contract", choices["Contract"])
internet = st.selectbox("Internet service", choices["InternetService"])

if internet == "No":
    security = NO_INTERNET
    support = NO_INTERNET
else:
    security = st.radio("Online security", ["No", "Yes"], horizontal=True)
    support = st.radio("Tech support", ["No", "Yes"], horizontal=True)

payment = st.selectbox("Payment method", choices["PaymentMethod"])
paperless = st.radio("Paperless billing", ["No", "Yes"], horizontal=True)

if st.button("Check this customer", type="primary"):
    customer = {
        "tenure": tenure,
        "MonthlyCharges": charges,
        "Contract": contract,
        "InternetService": internet,
        "OnlineSecurity": security,
        "TechSupport": support,
        "PaymentMethod": payment,
        "PaperlessBilling": paperless,
    }
    try:
        result = predict(customer, package)
    except ValueError as problem:
        st.error(str(problem))
        st.stop()

    st.metric("Chance of leaving", f"{result['probability']:.0%}")
    if result["send_voucher"]:
        st.write("Above the limit. Send a voucher.")
    else:
        st.write("Below the limit. No voucher needed.")
    for warning in result["warnings"]:
        st.warning(warning)

with st.expander("About the model"):
    st.write(
        f"Logistic regression, trained on {package['trained_on']}. "
        f"ROC-AUC on test customers: {package['test_roc_auc']:.2f}. "
        f"A voucher is suggested from {package['threshold']:.0%}."
    )
    st.write("It learned from one sample of a made-up company. Do not use it for real customers.")
