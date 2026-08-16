import streamlit as st

from database import (
    authenticate_user,
    create_user,
    create_password_reset_otp,
    reset_password_with_otp,
    OTP_EXPIRY_MINUTES,
)
from email_service import send_otp_email


def login_page():
    """
    Renders the login / signup UI using only native Streamlit
    components (no external CSS, no raw HTML). The whole card is
    kept in a narrower centered column so it doesn't stretch across
    the full width of the page.
    """

    left_spacer, center, right_spacer = st.columns([1, 1.4, 1])

    with center:

        st.markdown("## \u25c8 AutoAnalyst")
        st.caption("Intelligent Data Analysis & Machine Learning")

        st.divider()

        tab_login, tab_signup = st.tabs(["Sign In", "Create Account"])

        with tab_login:
            _render_login_tab()

        with tab_signup:
            _render_signup_tab()


def _render_login_tab():

    st.subheader("Welcome back")

    if "show_forgot_password" not in st.session_state:
        st.session_state.show_forgot_password = False

    email = st.text_input("Email", key="login_email")
    password = st.text_input(
        "Password", type="password", key="login_password"
    )

    # Placed directly below the password field, as a small secondary
    # action rather than a competing primary button.
    if st.button(
        "Forgot your password?",
        key="toggle_forgot_password",
        use_container_width=False,
    ):
        st.session_state.show_forgot_password = (
            not st.session_state.show_forgot_password
        )

    signin_clicked = st.button(
        "Sign In",
        type="primary",
        use_container_width=True,
        key="login_submit",
    )

    if signin_clicked:

        if not email or not password:
            st.error("Please enter both email and password.")

        else:
            user = authenticate_user(email, password)

            if user is None:
                st.error("Invalid email or password.")

            else:
                user_id, name, user_email = user

                st.session_state.logged_in = True
                st.session_state.user_id = user_id
                st.session_state.user_name = name
                st.session_state.user_email = user_email

                st.rerun()

    if st.session_state.show_forgot_password:
        st.divider()
        _render_forgot_password_section()


def _render_signup_tab():

    st.subheader("Create your account")

    with st.form("signup_form", clear_on_submit=False):

        name = st.text_input("Full Name", key="signup_name")
        email = st.text_input("Email", key="signup_email")
        password = st.text_input(
            "Password", type="password", key="signup_password"
        )
        confirm_password = st.text_input(
            "Confirm Password", type="password", key="signup_confirm"
        )

        submitted = st.form_submit_button(
            "Create Account", type="primary", use_container_width=True
        )

        if submitted:

            if not name or not email or not password:
                st.error("Please fill in all fields.")

            elif password != confirm_password:
                st.error("Passwords do not match.")

            elif len(password) < 6:
                st.error("Password must be at least 6 characters long.")

            else:
                success, message = create_user(name, email, password)

                if success:
                    st.success(message)
                    st.info("You can now sign in using the Sign In tab.")

                else:
                    st.error(message)


def _render_forgot_password_section():
    """
    Two-stage inline forgot-password flow, shown directly on the
    Sign In tab (toggled via the "Forgot your password?" button):
      1. User enters their account email -> an OTP is emailed to
         them and a "verify code" form appears.
      2. User enters the OTP + a new password -> password is reset
         if the code is valid.
    """

    st.subheader("Reset your password")
    st.caption(
        "Enter your account email and we'll send a one-time "
        "verification code to reset your password."
    )

    if "otp_sent_email" not in st.session_state:
        st.session_state.otp_sent_email = None

    with st.form("forgot_password_request_form", clear_on_submit=False):

        request_email = st.text_input(
            "Account Email", key="forgot_request_email"
        )

        request_submitted = st.form_submit_button(
            "Send Verification Code", use_container_width=True
        )

        if request_submitted:

            if not request_email:
                st.error("Please enter your account email.")

            else:
                otp = create_password_reset_otp(request_email)

                if otp is None:
                    # Intentionally vague: don't reveal whether the
                    # email exists in the system.
                    st.info(
                        "If an account exists with that email, a "
                        "verification code has been sent to it."
                    )
                    st.session_state.otp_sent_email = None

                else:
                    user_name = request_email.split("@")[0]

                    sent, send_message = send_otp_email(
                        request_email, user_name, otp
                    )

                    if sent:
                        st.success(send_message)
                        st.session_state.otp_sent_email = request_email

                    else:
                        st.error(send_message)
                        st.session_state.otp_sent_email = None

    if st.session_state.otp_sent_email:

        st.divider()

        st.write(
            f"Enter the {OTP_EXPIRY_MINUTES}-minute code sent to "
            f"**{st.session_state.otp_sent_email}**."
        )

        with st.form("forgot_password_verify_form", clear_on_submit=False):

            otp_input = st.text_input(
                "Verification Code", key="forgot_otp_input", max_chars=6
            )
            new_password = st.text_input(
                "New Password", type="password", key="forgot_new_password"
            )
            confirm_new_password = st.text_input(
                "Confirm New Password",
                type="password",
                key="forgot_confirm_password",
            )

            reset_submitted = st.form_submit_button(
                "Reset Password", type="primary", use_container_width=True
            )

            if reset_submitted:

                if not otp_input or not new_password:
                    st.error("Please fill in all fields.")

                elif new_password != confirm_new_password:
                    st.error("New passwords do not match.")

                elif len(new_password) < 6:
                    st.error(
                        "New password must be at least 6 characters long."
                    )

                else:
                    success, message = reset_password_with_otp(
                        st.session_state.otp_sent_email,
                        otp_input,
                        new_password,
                    )

                    if success:
                        st.success(message)
                        st.info("You can now sign in with your new password.")
                        st.session_state.otp_sent_email = None
                        st.session_state.show_forgot_password = False

                    else:
                        st.error(message)

        if st.button("Cancel / use a different email", key="cancel_forgot_password"):
            st.session_state.otp_sent_email = None
            st.rerun()