
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path


# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)


# --------------------------------------------------
# 2. CUSTOM DARK THEME
# --------------------------------------------------

st.markdown("""
<style>

/* Main application background */
.stApp {
    background: linear-gradient(135deg, #0B1120 0%, #111827 100%);
    color: #F1F5F9;
}

/* Main content area */
.main .block-container {
    padding-top: 2.5rem;
    padding-bottom: 3rem;
    max-width: 1200px;
}

/* Headings */
h1, h2, h3 {
    color: #F8FAFC !important;
    font-weight: 700 !important;
}

/* Paragraphs and labels */
p, label, .stMarkdown {
    color: #CBD5E1;
}

/* Input fields */
.stTextInput input,
.stNumberInput input,
.stSelectbox div[data-baseweb="select"] {
    background-color: #1E293B !important;
    color: #F8FAFC !important;
    border-radius: 8px !important;
}

/* Form containers */
[data-testid="stForm"] {
    background-color: #172033;
    border: 1px solid #293548;
    border-radius: 14px;
    padding: 24px;
}

/* Buttons */
.stButton button,
.stFormSubmitButton button {
    background: linear-gradient(90deg, #6366F1, #8B5CF6);
    color: white !important;
    border: none;
    border-radius: 9px;
    padding: 0.6rem 1.2rem;
    font-weight: 600;
    transition: 0.2s ease;
}

.stButton button:hover,
.stFormSubmitButton button:hover {
    background: linear-gradient(90deg, #4F46E5, #7C3AED);
    border: none;
    transform: translateY(-1px);
}

/* Metric cards */
[data-testid="stMetric"] {
    background-color: #172033;
    border: 1px solid #293548;
    padding: 20px;
    border-radius: 12px;
}

/* Dividers */
hr {
    border-color: #293548;
}

/* Progress bar */
.stProgress > div > div > div {
    background-color: #8B5CF6;
}

/* Hide Streamlit branding */
#MainMenu {
    visibility: hidden;
}

footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# 3. LOAD TRAINED MODEL AND THRESHOLD
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "customer_churn_xgboost.pkl"
THRESHOLD_PATH = BASE_DIR / "models" / "optimal_threshold.pkl"


@st.cache_resource
def load_model():
    model = joblib.load(MODEL_PATH)
    threshold = joblib.load(THRESHOLD_PATH)

    return model, threshold


try:
    model, threshold = load_model()

except Exception as e:
    st.error(f"Could not load the model files: {e}")
    st.stop()


# --------------------------------------------------
# 4. PROFESSIONAL DASHBOARD HEADER
# --------------------------------------------------

st.markdown("""
<div style="background: linear-gradient(120deg, #172554, #312E81, #4C1D95); padding: 30px; border-radius: 16px; border: 1px solid #4338CA; margin-bottom: 25px;">
<div style="color: #A5B4FC; font-size: 13px; font-weight: 600; letter-spacing: 2px;">CUSTOMER INTELLIGENCE PLATFORM</div>
<h1 style="color: white; font-size: 34px; margin-top: 10px; margin-bottom: 8px;">Customer Churn Prediction</h1>
<p style="color: #CBD5E1; font-size: 15px; margin-bottom: 0;">AI-powered customer retention and churn risk analysis.</p>
</div>
""", unsafe_allow_html=True)



# Model status indicator (model has loaded successfully)

st.markdown("""
<div style="display: flex; align-items: center; gap: 10px; margin-bottom: 20px;">
<span style="height: 9px; width: 9px; background-color: #22C55E; border-radius: 50%; display: inline-block;"></span>
<span style="color: #94A3B8; font-size: 13px;">XGBoost Prediction Engine | Model Loaded</span>
</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# 5. CUSTOMER INPUT FORM
# --------------------------------------------------

st.header("Enter Customer Details")

st.caption(
    "Enter the customer's information, service subscriptions, "
    "and billing details to estimate churn risk."
)

with st.form("customer_form"):

    # Customer information and services
    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Customer Information")

        gender = st.selectbox(
            "Gender",
            ["Female", "Male"]
        )

        senior_citizen = st.selectbox(
            "Senior Citizen",
            [0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )

        partner = st.selectbox(
            "Has Partner?",
            ["Yes", "No"]
        )

        dependents = st.selectbox(
            "Has Dependents?",
            ["Yes", "No"]
        )

        tenure = st.number_input(
            "Tenure (months)",
            min_value=0,
            max_value=72,
            value=12
        )

        contract = st.selectbox(
            "Contract",
            ["Month-to-month", "One year", "Two year"]
        )

        paperless_billing = st.selectbox(
            "Paperless Billing",
            ["Yes", "No"]
        )

        payment_method = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)"
            ]
        )

    with col2:

        st.subheader("Services and Subscriptions")

        phone_service = st.selectbox(
            "Phone Service",
            ["Yes", "No"]
        )

        multiple_lines = st.selectbox(
            "Multiple Lines",
            ["No", "Yes", "No phone service"]
        )

        internet_service = st.selectbox(
            "Internet Service",
            ["DSL", "Fiber optic", "No"]
        )

        online_security = st.selectbox(
            "Online Security",
            ["Yes", "No", "No internet service"]
        )

        online_backup = st.selectbox(
            "Online Backup",
            ["Yes", "No", "No internet service"]
        )

        device_protection = st.selectbox(
            "Device Protection",
            ["Yes", "No", "No internet service"]
        )

        tech_support = st.selectbox(
            "Tech Support",
            ["Yes", "No", "No internet service"]
        )

        streaming_tv = st.selectbox(
            "Streaming TV",
            ["Yes", "No", "No internet service"]
        )

        streaming_movies = st.selectbox(
            "Streaming Movies",
            ["Yes", "No", "No internet service"]
        )

    # Billing information
    st.subheader("Billing Details")

    col3, col4 = st.columns(2)

    with col3:

        monthly_charges = st.number_input(
            "Monthly Charges",
            min_value=0.0,
            value=70.0,
            step=1.0
        )

    with col4:

        total_charges = st.number_input(
            "Total Charges",
            min_value=0.0,
            value=840.0,
            step=10.0
        )

    submitted = st.form_submit_button(
        "Predict Churn",
        use_container_width=True
    )


# --------------------------------------------------
# 6. PREDICTION
# --------------------------------------------------

if submitted:

    # ----------------------------------------------
    # Feature 1: Tenure Group
    # ----------------------------------------------

    bins = [0, 12, 24, 48, 60, 72]

    labels = [
        "New Customer",
        "Short-term",
        "Medium-term",
        "Long-term",
        "Very Long-term"
    ]

    tenure_group = pd.cut(
        pd.Series([tenure]),
        bins=bins,
        labels=labels,
        include_lowest=True
    ).astype(str).iloc[0]


    # ----------------------------------------------
    # Feature 2: Total Services
    # ----------------------------------------------

    service_values = [
        phone_service,
        multiple_lines,
        online_security,
        online_backup,
        device_protection,
        tech_support,
        streaming_tv,
        streaming_movies
    ]

    total_services = (
        sum(value == "Yes" for value in service_values)
        + int(internet_service != "No")
    )


    # ----------------------------------------------
    # Feature 3: Average Monthly Spending
    # ----------------------------------------------

    if tenure > 0:

        avg_monthly_spending = total_charges / tenure

    else:

        avg_monthly_spending = monthly_charges


    # ----------------------------------------------
    # Create Input DataFrame
    # ----------------------------------------------

    input_data = pd.DataFrame([{

        "gender": gender,
        "SeniorCitizen": senior_citizen,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
        "tenure_group": tenure_group,
        "total_services": total_services,
        "avg_monthly_spending": avg_monthly_spending

    }])


    # ----------------------------------------------
    # Ensure Exact Training Feature Order
    # ----------------------------------------------

    MODEL_COLUMNS = [
        "gender",
        "SeniorCitizen",
        "Partner",
        "Dependents",
        "tenure",
        "PhoneService",
        "MultipleLines",
        "InternetService",
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
        "Contract",
        "PaperlessBilling",
        "PaymentMethod",
        "MonthlyCharges",
        "TotalCharges",
        "tenure_group",
        "total_services",
        "avg_monthly_spending"
    ]

    input_data = input_data[MODEL_COLUMNS]


    # ----------------------------------------------
    # Generate Churn Probability
    # ----------------------------------------------

    probability = model.predict_proba(input_data)[0][1]

    # Apply validation-selected threshold
    prediction = int(probability >= threshold)


    # --------------------------------------------------
    # 7. PROFESSIONAL PREDICTION RESULT CARDS
    # --------------------------------------------------

    st.divider()

    st.markdown("""
    <h2 style="margin-bottom: 20px;">
        Prediction Results
    </h2>
    """, unsafe_allow_html=True)


    # Risk information
    risk_color = "#EF4444" if prediction == 1 else "#22C55E"

    risk_text = "HIGH RISK" if prediction == 1 else "LOW RISK"

    risk_description = (
        "Customer is predicted to churn."
        if prediction == 1
        else "Customer is predicted to stay."
    )


    # ----------------------------------------------
    # Result Cards
    # ----------------------------------------------

    # ----------------------------------------------
    # Result Cards
    # ----------------------------------------------

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown(
            f"""<div style="background:#172033;border:1px solid #293548;border-radius:14px;padding:22px;min-height:145px;">
            <div style="color:#94A3B8;font-size:13px;">CHURN PROBABILITY</div>
            <div style="color:#A78BFA;font-size:32px;font-weight:700;margin-top:12px;">{probability * 100:.2f}%</div>
            </div>""",
            unsafe_allow_html=True
        )

    with col2:
        st.markdown(
            f"""<div style="background:#172033;border:1px solid #293548;border-radius:14px;padding:22px;min-height:145px;">
            <div style="color:#94A3B8;font-size:13px;">CUSTOMER RISK</div>
            <div style="color:{risk_color};font-size:27px;font-weight:700;margin-top:12px;">{risk_text}</div>
            <div style="color:#94A3B8;font-size:12px;">{risk_description}</div>
            </div>""",
            unsafe_allow_html=True
        )

    with col3:
        st.markdown(
            f"""<div style="background:#172033;border:1px solid #293548;border-radius:14px;padding:22px;min-height:145px;">
            <div style="color:#94A3B8;font-size:13px;">DECISION THRESHOLD</div>
            <div style="color:#38BDF8;font-size:32px;font-weight:700;margin-top:12px;">{threshold:.2f}</div>
            </div>""",
            unsafe_allow_html=True
        ) 

    # ----------------------------------------------
    # Churn Probability Indicator
    # ----------------------------------------------

    st.markdown("<br>", unsafe_allow_html=True)

    st.markdown("""
    <div style="
        background: #172033;
        border: 1px solid #293548;
        border-radius: 14px;
        padding: 22px 22px 5px 22px;
    ">
        <div style="
            color: #F8FAFC;
            font-size: 17px;
            font-weight: 600;
            margin-bottom: 12px;
        ">
            Churn Probability Indicator
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.progress(float(probability))

    st.caption(
        f"Predicted probability: {probability * 100:.2f}%"
    )


    # ----------------------------------------------
    # Prediction Explanation
    # ----------------------------------------------

    if prediction == 1:

        st.error(
            "⚠️ High Churn Risk: Customer is predicted to churn."
        )

    else:

        st.success(
            "✅ Low Churn Risk: Customer is predicted to stay."
        )


    st.caption(
        "The prediction uses the probability threshold selected "
        "during model validation. It is a model estimate, not a guarantee."
    )


    # ----------------------------------------------
    # View Engineered Features
    # ----------------------------------------------

    with st.expander("View Engineered Customer Features"):

        st.dataframe(
            input_data.T.rename(columns={0: "Customer Value"}),
            use_container_width=True
        )

