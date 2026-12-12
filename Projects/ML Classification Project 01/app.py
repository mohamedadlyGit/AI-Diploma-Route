from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


PROJECT_DIR = Path(__file__).resolve().parent
YES_NO = ["No", "Yes"]
INTERNET_ADD_ONS = {
    "OnlineSecurity": "Online security",
    "OnlineBackup": "Online backup",
    "DeviceProtection": "Device protection",
    "TechSupport": "Tech support",
    "StreamingTV": "Streaming TV",
    "StreamingMovies": "Streaming movies",
}


def load_artifacts():
    model = joblib.load(PROJECT_DIR / "best_model.pkl")
    preprocessing = joblib.load(PROJECT_DIR / "preprocessing.pkl")
    return model, preprocessing


def prepare_customer(customer, preprocessing, feature_names):
    # Apply the same encoders and scaler that were fitted in the notebook.
    row = pd.DataFrame([customer])
    row["TotalCharges"] = pd.to_numeric(row["TotalCharges"]).fillna(
        preprocessing["total_charges_median"]
    )
    for column, mapping in preprocessing["label_mapping"].items():
        row[column] = row[column].map(mapping)

    ordinal = preprocessing["ordinal_encoder"]
    row[ordinal.feature_names_in_] = ordinal.transform(row[ordinal.feature_names_in_])

    one_hot = preprocessing["one_hot_encoder"]
    encoded = pd.DataFrame(
        one_hot.transform(row[one_hot.feature_names_in_]),
        columns=one_hot.get_feature_names_out(),
        index=row.index,
    )
    row = pd.concat([row.drop(columns=one_hot.feature_names_in_), encoded], axis=1)

    scaler = preprocessing["scaler"]
    row[scaler.feature_names_in_] = scaler.transform(row[scaler.feature_names_in_])
    return row.loc[:, feature_names]


st.set_page_config(page_title="Telco Churn Predictor", layout="wide")
st.title("Telco Churn Predictor")

with st.form("customer_details"):
    account, customer_details, services = st.columns(3)

    with account:
        st.subheader("Account")
        contract = st.selectbox("Contract type", ["Month-to-month", "One year", "Two year"])
        tenure = st.number_input("Tenure (months)", min_value=0, value=12)
        monthly_charges = st.number_input("Monthly charges ($)", min_value=0.0, value=65.0)
        total_charges = st.number_input(
            "Total charges ($)", min_value=0.0, value=None,
            help="Enter the customer's total billed amount. A blank uses the training median.",
        )
        payment_method = st.selectbox(
            "Payment method",
            ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
        )
        paperless = st.selectbox("Paperless billing", YES_NO, index=1)

    with customer_details:
        st.subheader("Customer")
        gender = st.selectbox("Gender", ["Female", "Male"])
        senior = st.selectbox("Senior citizen", YES_NO)
        partner = st.selectbox("Partner", YES_NO)
        dependents = st.selectbox("Dependents", YES_NO)

    with services:
        st.subheader("Services")
        phone = st.selectbox("Phone service", YES_NO, index=1)
        multiple_lines = st.selectbox("Multiple lines", YES_NO)
        internet = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"])
        add_ons = st.multiselect(
            "Internet add-ons", list(INTERNET_ADD_ONS.values()),
            help="Applies only when the customer has internet service.",
        )

    submitted = st.form_submit_button("Predict", type="primary")

if submitted:
    try:
        model, preprocessing = load_artifacts()
    except FileNotFoundError:
        st.error("Model or preprocessing file missing. Run Step 4 in the notebook to create both files.")
        st.stop()

    # Use the same values the original data uses when a service is unavailable.
    customer = {
        "Contract": contract,
        "tenure": tenure,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
        "PaymentMethod": payment_method,
        "PaperlessBilling": paperless,
        "gender": gender,
        "SeniorCitizen": int(senior == "Yes"),
        "Partner": partner,
        "Dependents": dependents,
        "PhoneService": phone,
        "MultipleLines": multiple_lines if phone == "Yes" else "No phone service",
        "InternetService": internet,
    }
    for column, label in INTERNET_ADD_ONS.items():
        customer[column] = "Yes" if label in add_ons else "No"
        if internet == "No":
            customer[column] = "No internet service"

    model_input = prepare_customer(customer, preprocessing, model.feature_names_in_)
    prediction = model.predict(model_input)[0]
    churn_score = model.predict_proba(model_input)[0, 1]
    if prediction == 1:
        st.warning("This customer is at risk of leaving.")
    else:
        st.success("This customer is likely to stay.")
    st.metric("Model churn score", f"{churn_score:.1%}")
    st.caption("The model uses a 50% cutoff for the at-risk label.")
