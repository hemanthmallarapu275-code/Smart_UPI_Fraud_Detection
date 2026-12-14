import streamlit as st
import joblib
import random
import uuid
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
from pathlib import Path

# Resolve project files relative to this app.py file
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"

# Page configuration
st.set_page_config(
    page_title="UPI Fraud Detection",
    page_icon="🛡️",
    layout="wide"
)

# Load trained model
model_data = joblib.load(MODEL_DIR / "upi_fraud_model.pkl")

model = model_data["model"]
numeric_imputer = model_data["numeric_imputer"]
categorical_imputer = model_data["categorical_imputer"]
encoder = model_data["encoder"]

numeric_features = model_data["numeric_features"]
categorical_features = model_data["categorical_features"]

score_min = model_data["score_min"]
score_max = model_data["score_max"]

# Initialize session state
if "transaction_result" not in st.session_state:
    st.session_state.transaction_result = None

if "transaction_history" not in st.session_state:
    st.session_state.transaction_history = []

if "generated_otp" not in st.session_state:
    st.session_state.generated_otp = None

if "otp_verified" not in st.session_state:
    st.session_state.otp_verified = False

if "otp_failed" not in st.session_state:
    st.session_state.otp_failed = False

# Keep form values in separate session-state variables.
# Streamlit may clear widget values when navigating to another page,
# so these saved values are used to restore the form when returning.
form_defaults = {
    "sender_name": "",
    "sender_upi": "",
    "email": "",
    "balance": 10000.0,
    "receiver_upi": "",
    "amount": 500.0,
    "frequency": 5,
    "device": "Android",
    "location": "Tier 1",
}

for field, default_value in form_defaults.items():
    saved_key = f"saved_{field}"
    widget_key = f"form_{field}"

    if saved_key not in st.session_state:
        st.session_state[saved_key] = default_value

    # Restore a widget value if Streamlit cleared it during page navigation.
    if widget_key not in st.session_state:
        st.session_state[widget_key] = st.session_state[saved_key]


def start_new_transaction():
    """Clear the current transaction and reset the form, but keep history."""
    st.session_state.transaction_result = None
    st.session_state.generated_otp = None
    st.session_state.otp_verified = False
    st.session_state.otp_failed = False
    st.session_state.pop("dashboard_entered_otp", None)

    # Reset all form fields to their original defaults.
    for field, default_value in form_defaults.items():
        st.session_state[f"saved_{field}"] = default_value
        st.session_state[f"form_{field}"] = default_value


# Application heading
st.success("Fraud Detection Model Loaded Successfully!")

st.title("🛡️ Smart UPI Fraud Detection System")
st.write("ML-Based Anomaly Identification in UPI Payments")

st.divider()

st.header("UPI Transaction Details")

# Transaction form
with st.form("transaction_form"):

    col1, col2 = st.columns(2)

    with col1:
        sender_name = st.text_input("Sender Name", key="form_sender_name")
        sender_upi = st.text_input("Sender UPI ID", key="form_sender_upi")
        email = st.text_input("Email ID", key="form_email")

        balance = st.number_input(
            "Account Balance (₹)",
            min_value=0.0,
            value=10000.0,
            step=500.0,
            key="form_balance"
        )

        receiver_upi = st.text_input("Receiver UPI ID", key="form_receiver_upi")

    with col2:
        amount = st.number_input(
            "Transaction Amount (₹)",
            min_value=1.0,
            value=500.0,
            step=100.0,
            key="form_amount"
        )

        frequency = st.number_input(
            "Transaction Frequency",
            min_value=1,
            value=5,
            key="form_frequency"
        )

        device = st.selectbox(
            "Device Information",
            ["Android", "iOS", "Web"],
            key="form_device"
        )

        location = st.selectbox(
            "Location",
            ["Tier 1", "Tier 2", "Tier 3"],
            key="form_location"
        )

    submitted = st.form_submit_button("Submit Transaction")


# Process submitted transaction
if submitted:

    # Save the entered form values separately from widget state.
    # They remain available when the user visits the SMS Inbox and returns.
    for field in form_defaults:
        st.session_state[f"saved_{field}"] = st.session_state[f"form_{field}"]

    # Reset previous transaction results
    st.session_state.transaction_result = None
    st.session_state.generated_otp = None
    st.session_state.otp_verified = False
    st.session_state.otp_failed = False

    st.session_state.pop("entered_otp", None)

    if not sender_name or not sender_upi or not email or not receiver_upi:

        st.warning("Please fill in all required details.")

    elif amount > balance:

        st.error("Transaction amount cannot exceed account balance.")

    else:

        # Capture transaction time
        transaction_time = datetime.now()

        transaction_id = "UPI" + uuid.uuid4().hex[:8].upper()

        transaction_hour = transaction_time.hour

        is_weekend = int(transaction_time.weekday() >= 5)

        is_night = int(
            transaction_hour >= 22 or transaction_hour < 6
        )

        # Prepare numerical features
        numeric_data = {
            "amount": amount,
            "hour_of_day": transaction_hour,
            "is_weekend": is_weekend,
            "is_night_transaction": is_night,
            "time_since_last_txn_min": 60,
            "first_transaction_flag": 0,
            "user_avg_monthly_txn": frequency,
            "user_avg_txn_value": amount,
            "user_loyalty_score": 0.5,
            "new_device_flag": 0,
            "ip_location_mismatch": 0,
            "failed_attempts_last_24h": 0,
            "transaction_velocity": frequency,
            "amount_deviation_score": 0.5,
            "transaction_frequency_score": frequency,
            "recurring_payment_flag": 0
        }

        # Prepare categorical features
        categorical_data = {
            "receiver_type": "Merchant",
            "transaction_type": "P2M",
            "payment_app": "GPay",
            "device_type": device,
            "user_city_tier": location,
            "user_kyc_status": "Verified"
        }

        # Convert data into model input format
        numeric_df = pd.DataFrame(
            [numeric_data],
            columns=numeric_features
        )

        categorical_df = pd.DataFrame(
            [categorical_data],
            columns=categorical_features
        )

        # Handle missing values
        numeric_processed = numeric_imputer.transform(numeric_df)

        categorical_processed = categorical_imputer.transform(
            categorical_df
        )

        # Encode categorical features
        categorical_encoded = encoder.transform(
            categorical_processed
        )

        # Combine all features
        final_input = np.hstack([
            numeric_processed,
            categorical_encoded
        ])

        # Predict transaction anomaly
        prediction = model.predict(final_input)

        if prediction[0] == -1:

            fraud_status = "Suspicious Transaction"
            transaction_status = "Blocked - Suspicious"

            final_status = "Rejected"
            otp_status = "Not Required"

        else:

            fraud_status = "Normal Transaction"
            transaction_status = "Safe - OTP Required"

            final_status = "Pending"
            otp_status = "Pending"

            # Generate OTP
            st.session_state.generated_otp = str(
                random.randint(100000, 999999)
            )

        # Calculate anomaly score
        anomaly_score = -model.decision_function(final_input)[0]

        # Calculate fraud risk score
        if score_max != score_min:

            fraud_risk_score = (
                (anomaly_score - score_min) /
                (score_max - score_min)
            ) * 100

        else:
            fraud_risk_score = 0

        fraud_risk_score = np.clip(
            fraud_risk_score, 0, 100
        )

        # Store transaction results
        st.session_state.transaction_result = {
            "transaction_id": transaction_id,
            "sender_name": sender_name,
            "sender_upi": sender_upi,
            "email": email,
            "balance": balance,
            "receiver_upi": receiver_upi,
            "amount": amount,
            "transaction_time": transaction_time,
            "frequency": frequency,
            "device": device,
            "location": location,
            "fraud_status": fraud_status,
            "anomaly_score": anomaly_score,
            "fraud_risk_score": fraud_risk_score,
            "transaction_status": transaction_status,
            "is_normal": prediction[0] == 1
        }

        # Store transaction in history
        st.session_state.transaction_history.append({
            "Transaction ID": transaction_id,
            "Amount": amount,
            "Frequency": frequency,
            "Anomaly Score": round(float(anomaly_score), 4),
            "Fraud Risk Score": round(float(fraud_risk_score), 2),
            "Prediction": fraud_status,
            "Status": transaction_status,
            "OTP Verification": otp_status,
            "Final Status": final_status
        })


# Display transaction results
if st.session_state.transaction_result is not None:

    result = st.session_state.transaction_result

    st.divider()

    st.header("Transaction Analysis")

    # Transaction details
    st.subheader("Transaction Details")

    st.write("**Transaction ID:**", result["transaction_id"])
    st.write("**Sender Name:**", result["sender_name"])
    st.write("**Sender UPI ID:**", result["sender_upi"])
    st.write("**Receiver UPI ID:**", result["receiver_upi"])
    st.write("**Transaction Amount:** ₹", result["amount"])

    st.write(
        "**Transaction Time:**",
        result["transaction_time"].strftime("%d-%m-%Y %I:%M:%S %p")
    )

    st.write("**Transaction Frequency:**", result["frequency"])
    st.write("**Device Information:**", result["device"])
    st.write("**Location:**", result["location"])

    # Fraud detection result
    st.subheader("Fraud Detection Result")

    if result["is_normal"]:
        st.success("Normal Transaction Detected!")

    else:
        st.error("Anomalous Transaction Detected!")

    st.write("**Fraud Prediction:**", result["fraud_status"])

    # Risk analysis
    st.subheader("Transaction Risk Analysis")

    st.metric(
        "Anomaly Score",
        f'{result["anomaly_score"]:.4f}'
    )

    st.metric(
        "Fraud Risk Score",
        f'{result["fraud_risk_score"]:.2f} / 100'
    )
    
    # Transaction Status
    st.subheader("Transaction Status")

    if result["is_normal"]:

        st.success("Transaction Status: Safe")

        st.info(
            "An OTP has been generated. "
            "Please check the SMS Inbox and enter it below."
            )

        st.page_link(
            "pages/2_SMS_Inbox.py",
            label="📩 Open SMS Inbox"
        )

        st.divider()

        st.subheader("Verify Transaction")

        if st.session_state.otp_verified:

            st.success("OTP Verified Successfully!")
            st.success("Final Transaction Status: Approved")
            st.button(
                "➕ Start New Transaction",
                on_click=start_new_transaction,
                key="new_transaction_after_approval"
            )

        elif st.session_state.otp_failed:

            st.error("Invalid OTP!")
            st.error("Final Transaction Status: Rejected")
            st.button(
                "➕ Start New Transaction",
                on_click=start_new_transaction,
                key="new_transaction_after_rejection"
            )

        else:
            with st.form("dashboard_otp_form"):
                entered_otp = st.text_input(
                    "Enter the 6-digit OTP",
                    max_chars=6,
                    type="password",
                    key="dashboard_entered_otp"
                )
                verify_button = st.form_submit_button("Verify OTP")

            if verify_button:
                if entered_otp == st.session_state.generated_otp:
                    st.session_state.otp_verified = True
                    st.session_state.otp_failed = False
                    verification_status = "Verified"
                    final_status = "Approved"
                else:
                    st.session_state.otp_verified = False
                    st.session_state.otp_failed = True
                    verification_status = "Failed"
                    final_status = "Rejected"

                for record in st.session_state.transaction_history:
                    if record["Transaction ID"] == result["transaction_id"]:
                        record["OTP Verification"] = verification_status
                        record["Final Status"] = final_status
                        break

                st.rerun()

    else:
        st.error("Transaction Status: Blocked")
        st.write("OTP Verification: Not Required")
        st.error("Final Transaction Status: Rejected")
        st.button(
            "➕ Start New Transaction",
            on_click=start_new_transaction,
            key="new_transaction_after_block"
        )


# Dashboard
st.divider()

st.header("📊 Transaction Dashboard")

if st.session_state.transaction_history:

    history_df = pd.DataFrame(
        st.session_state.transaction_history
    )

    total_transactions = len(history_df)

    fraud_detected = (
        history_df["Prediction"] == "Suspicious Transaction"
    ).sum()

    safe_transactions = (
        history_df["Prediction"] == "Normal Transaction"
    ).sum()

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Transactions",
        total_transactions
    )

    col2.metric(
        "Fraud Detected",
        fraud_detected
    )

    col3.metric(
        "Safe Transactions",
        safe_transactions
    )

    # Fraud vs Legitimate Pie Chart
    
    st.divider()

    st.subheader("Fraud vs Legitimate Transactions")

    fig, ax = plt.subplots(figsize=(5, 3))

    ax.pie(
        [fraud_detected, safe_transactions],
        labels=["Fraudulent", "Legitimate"],
        autopct="%1.1f%%",
        startangle=90,
        radius=0.8,
        textprops={"fontsize": 9}
        )
    ax.set_title("Fraud vs Legitimate Transactions", fontsize=11)

    st.pyplot(fig, use_container_width=False)

    plt.close(fig)
    
    # Transaction Amount Bar Chart
    st.divider()

    st.subheader("Transaction Amount Analysis")

    fig, ax = plt.subplots(figsize=(5, 3))

    ax.bar(
        range(1, len(history_df) + 1),
        history_df["Amount"],
        width=0.5
        )

    ax.set_xlabel("Transaction Number", fontsize=9)
    ax.set_ylabel("Transaction Amount (₹)", fontsize=9)
    ax.set_title("Transaction Amount Analysis", fontsize=11)

    ax.tick_params(axis="both", labelsize=8)

    fig.tight_layout()

    st.pyplot(fig, use_container_width=False)

    plt.close(fig)
    
    # Transaction Frequency Line Chart
    st.divider()

    st.subheader("Transaction Frequency Analysis")

    fig, ax = plt.subplots(figsize=(5, 3))

    ax.plot(
        range(1, len(history_df) + 1),
        history_df["Frequency"],
        marker="o",
        linewidth=1.5
        )
    ax.set_xlabel("Transaction Number", fontsize=9)
    ax.set_ylabel("Transaction Frequency", fontsize=9)
    ax.set_title("Transaction Frequency Analysis", fontsize=11)

    ax.tick_params(axis="both", labelsize=8)

    fig.tight_layout()

    st.pyplot(fig, use_container_width=False)

    plt.close(fig)

    # Anomaly Score Comparison Chart
    st.divider()

    st.subheader("Anomaly Score Comparison")

    fig, ax = plt.subplots(figsize=(5, 3))

    ax.bar(
        range(1, len(history_df) + 1),
        history_df["Anomaly Score"],
        width=0.5
        )

    ax.set_xlabel("Transaction Number", fontsize=9)
    ax.set_ylabel("Anomaly Score", fontsize=9)
    ax.set_title("Anomaly Score Comparison", fontsize=11)

    ax.tick_params(axis="both", labelsize=8)

    fig.tight_layout()

    st.pyplot(fig, use_container_width=False)

    plt.close(fig)

    # Confusion Matrix
    st.divider()

    st.subheader("Model Confusion Matrix")

    cm_df = pd.read_csv(
        MODEL_DIR / "confusion_matrix.csv",
        index_col=0
        )

    fig, ax = plt.subplots(figsize=(4, 3))

    im = ax.imshow(cm_df.values, cmap="Blues")

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])

    ax.set_xticklabels(["Normal", "Fraud"])
    ax.set_yticklabels(["Normal", "Fraud"])

    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("Actual Label")

    ax.set_title("Confusion Matrix")

    for i in range(2):
        for j in range(2):
            ax.text(
                j, i,
                cm_df.iloc[i, j],
                ha="center",
                va="center",
                fontsize=11
                )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.tight_layout()

    st.pyplot(fig, use_container_width=False)

    plt.close(fig)

    # Model Performance Metrics
    st.divider()
    st.subheader("Model Performance Metrics")

    metrics_df = pd.read_csv(MODEL_DIR / "model_metrics.csv")

    metric_values = metrics_df.iloc[0]

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Accuracy", f"{metric_values['Accuracy']:.2%}")
    col2.metric("Precision", f"{metric_values['Precision']:.2%}")
    col3.metric("Recall", f"{metric_values['Recall']:.2%}")
    col4.metric("F1 Score", f"{metric_values['F1 Score']:.2%}")

    # Transaction History
    st.divider()

    st.subheader("Transaction History")

    st.dataframe(
        history_df,
        use_container_width=True,
        hide_index=True
    )

else:

    st.info(
        "No transactions available yet. Submit a transaction to view dashboard statistics."
    )