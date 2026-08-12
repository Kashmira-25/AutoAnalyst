import streamlit as st

from database import authenticate_user, create_user


def login_page():
    """
    Renders the login / signup UI using only native Streamlit
    components (no external CSS, no raw HTML).
    """

    st.markdown("## \u25c8 AutoAnalyst")
    st.caption("Intelligent Data Analysis & Machine Learning")

    st.divider()

    tab_login, tab_signup = st.tabs(["Sign In", "Create Account"])

    with tab_login:
        st.subheader("Welcome back")

        with st.form("login_form", clear_on_submit=False):

            email = st.text_input("Email", key="login_email")
            password = st.text_input(
                "Password", type="password", key="login_password"
            )

            submitted = st.form_submit_button(
                "Sign In", type="primary", use_container_width=True
            )

            if submitted:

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

    with tab_signup:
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