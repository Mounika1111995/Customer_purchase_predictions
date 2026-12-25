
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# --------------------------------------------------
# 1. APPLICATION CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Customer Purchase Prediction",
    page_icon="🛒",
    layout="wide"
)

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "best_model.joblib"


# --------------------------------------------------
# 2. LOAD TRAINED MODEL
# --------------------------------------------------

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


st.title("Customer Purchase Intention Prediction")

st.write(
    "Predict whether an online shopping session is likely "
    "to result in a purchase using a machine learning model."
)

if not MODEL_PATH.exists():
    st.error(
        "Trained model not found. Run "
        "'python src/train_model.py' first."
    )
    st.stop()

model = load_model()


# --------------------------------------------------
# 3. USER INPUT FORM
# --------------------------------------------------

with st.form("purchase_prediction_form"):

    st.subheader("Browsing Activity")

    col1, col2 = st.columns(2)

    with col1:

        administrative = st.number_input(
            "Administrative pages visited",
            min_value=0,
            value=0
        )

        administrative_duration = st.number_input(
            "Administrative duration (seconds)",
            min_value=0.0,
            value=0.0
        )

        informational = st.number_input(
            "Informational pages visited",
            min_value=0,
            value=0
        )

        informational_duration = st.number_input(
            "Informational duration (seconds)",
            min_value=0.0,
            value=0.0
        )

        product_related = st.number_input(
            "Product-related pages visited",
            min_value=0,
            value=5
        )

        product_duration = st.number_input(
            "Product-related duration (seconds)",
            min_value=0.0,
            value=100.0
        )

        page_values = st.number_input(
            "Page value",
            min_value=0.0,
            value=0.0
        )

    with col2:

        bounce_rates = st.number_input(
            "Bounce rate",
            min_value=0.0,
            max_value=1.0,
            value=0.02
        )

        exit_rates = st.number_input(
            "Exit rate",
            min_value=0.0,
            max_value=1.0,
            value=0.04
        )

        special_day = st.selectbox(
            "Special day closeness",
            [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
        )

        month = st.selectbox(
            "Month",
            [
                "Feb", "Mar", "May", "June", "Jul",
                "Aug", "Sep", "Oct", "Nov", "Dec"
            ],
            index=2
        )

        visitor_type = st.selectbox(
            "Visitor type",
            [
                "Returning_Visitor",
                "New_Visitor",
                "Other"
            ]
        )

        weekend = st.selectbox(
            "Weekend?",
            ["False", "True"]
        )

    st.subheader("Visitor and Traffic Information")

    col3, col4 = st.columns(2)

    with col3:

        operating_system = st.selectbox(
            "Operating system code",
            list(range(1, 9))
        )

        browser = st.selectbox(
            "Browser code",
            list(range(1, 14))
        )

        region = st.selectbox(
            "Region code",
            list(range(1, 10))
        )

    with col4:

        traffic_type = st.selectbox(
            "Traffic type code",
            list(range(1, 21))
        )

    submitted = st.form_submit_button(
        "Predict Purchase Intention"
    )


# --------------------------------------------------
# 4. MAKE PREDICTION
# --------------------------------------------------

if submitted:

    input_data = pd.DataFrame([{
        "Administrative": administrative,
        "Administrative_Duration": administrative_duration,
        "Informational": informational,
        "Informational_Duration": informational_duration,
        "ProductRelated": product_related,
        "ProductRelated_Duration": product_duration,
        "BounceRates": bounce_rates,
        "ExitRates": exit_rates,
        "PageValues": page_values,
        "SpecialDay": special_day,
        "Month": str(month),
        "OperatingSystems": str(operating_system),
        "Browser": str(browser),
        "Region": str(region),
        "TrafficType": str(traffic_type),
        "VisitorType": str(visitor_type),
        "Weekend": str(weekend)
    }])

    try:

        probability = model.predict_proba(
            input_data
        )[0, 1]

        prediction = int(probability >= 0.5)

        st.subheader("Prediction Result")

        st.metric(
            "Estimated purchase probability",
            f"{probability:.2%}"
        )

        if prediction == 1:

            st.success(
                "Prediction: Purchase"
            )

        else:

            st.warning(
                "Prediction: No Purchase"
            )

        st.caption(
            "The 50% threshold is a demonstration default. "
            "The prediction is not a guarantee of actual behavior."
        )

    except Exception as error:

        st.error(
            f"Prediction failed: {error}"
        )
