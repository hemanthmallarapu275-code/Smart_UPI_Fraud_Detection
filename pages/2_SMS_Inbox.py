import streamlit as st

st.set_page_config(
    page_title="SMS Inbox",
    page_icon="📩",
    layout="centered"
)

st.title("📩 SMS Inbox")
st.write("Simulated UPI Transaction Messages")
st.divider()

# These values are shared with app.py through Streamlit session state.
result = st.session_state.get("transaction_result")
otp = st.session_state.get("generated_otp")

if result is not None and otp is not None and result.get("is_normal", False):
    st.subheader("New Message")
    st.info("UPI SECURITY ALERT")

    st.write(
        f"Your OTP for the UPI transaction of ₹{result['amount']} is:"
    )
    st.success(f"**{otp}**")

    st.caption(
        "This is a simulated SMS for project demonstration only. "
        "OTP verification must be completed on the main dashboard."
    )

    st.divider()
    st.write("**Transaction ID:**", result["transaction_id"])
    st.write("**Receiver UPI ID:**", result["receiver_upi"])
    st.write("**Transaction Amount:** ₹", result["amount"])

    if st.session_state.get("otp_verified", False):
        st.success("This transaction's OTP has already been verified.")
    elif st.session_state.get("otp_failed", False):
        st.warning("The OTP entered on the dashboard was incorrect.")
    else:
        st.info("Return to the main dashboard to enter and verify this OTP.")
else:
    st.warning(
        "No OTP is available. Please submit a normal transaction "
        "from the main dashboard first."
    )

st.divider()
st.page_link("app.py", label="← Back to Transaction Dashboard")
