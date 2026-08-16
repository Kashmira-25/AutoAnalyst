import smtplib
import ssl
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText

from config import SMTPConfig
from database import OTP_EXPIRY_MINUTES


def build_otp_email(to_email, user_name, otp):
    """
    Builds a MIMEMultipart email message containing the OTP, with
    both plain-text and HTML bodies.
    """

    message = MIMEMultipart("alternative")
    message["Subject"] = "Your AutoAnalyst password reset code"
    message["From"] = f"{SMTPConfig.FROM_NAME} <{SMTPConfig.FROM_EMAIL}>"
    message["To"] = to_email

    text_body = (
        f"Hi {user_name},\n\n"
        f"Your AutoAnalyst password reset code is: {otp}\n\n"
        f"This code expires in {OTP_EXPIRY_MINUTES} minutes. "
        f"If you did not request a password reset, you can safely "
        f"ignore this email.\n\n"
        f"- AutoAnalyst"
    )

    html_body = f"""
    <div style="font-family: Arial, sans-serif; max-width: 480px; margin: auto;">
        <h2 style="color: #4C78A8;">AutoAnalyst Password Reset</h2>
        <p>Hi {user_name},</p>
        <p>Your one-time password reset code is:</p>
        <p style="font-size: 28px; font-weight: bold; letter-spacing: 4px;
                   background: #F0F2F6; padding: 12px 20px; border-radius: 8px;
                   display: inline-block;">
            {otp}
        </p>
        <p>This code expires in <strong>{OTP_EXPIRY_MINUTES} minutes</strong>.</p>
        <p style="color: #888; font-size: 12px;">
            If you did not request a password reset, you can safely ignore
            this email.
        </p>
    </div>
    """

    message.attach(MIMEText(text_body, "plain"))
    message.attach(MIMEText(html_body, "html"))

    return message


def send_otp_email(to_email, user_name, otp):
    """
    Sends the OTP to the given email address using the SMTP
    settings configured in config.py.

    Automatically chooses implicit SSL (for port 465) vs STARTTLS
    (for port 587 and others) based on the configured port, since
    picking the wrong one for a given port is a common cause of
    silent connection failures.

    Returns:
        (True, message) if the email was sent successfully.
        (False, message) if sending failed or SMTP is not configured.
    """

    if not SMTPConfig.is_configured():
        return False, (
            "Email sending is not configured on this server. "
            "Set SMTP_HOST, SMTP_USERNAME, SMTP_PASSWORD, and "
            "SMTP_FROM_EMAIL (see .env.example)."
        )

    message = build_otp_email(to_email, user_name, otp)

    try:
        if SMTPConfig.PORT == 465:
            # Port 465 expects an immediate SSL handshake, not STARTTLS.
            context = ssl.create_default_context()

            with smtplib.SMTP_SSL(
                SMTPConfig.HOST, SMTPConfig.PORT, timeout=15, context=context
            ) as server:
                server.login(SMTPConfig.USERNAME, SMTPConfig.PASSWORD)
                server.sendmail(
                    SMTPConfig.FROM_EMAIL, [to_email], message.as_string()
                )

        else:
            # Ports 587 (and most others) use plaintext-then-upgrade.
            context = ssl.create_default_context()

            with smtplib.SMTP(SMTPConfig.HOST, SMTPConfig.PORT, timeout=15) as server:
                server.ehlo()

                if SMTPConfig.USE_TLS:
                    server.starttls(context=context)
                    server.ehlo()

                server.login(SMTPConfig.USERNAME, SMTPConfig.PASSWORD)
                server.sendmail(
                    SMTPConfig.FROM_EMAIL, [to_email], message.as_string()
                )

        return True, "Verification code sent to your email."

    except smtplib.SMTPAuthenticationError as error:
        return False, (
            "Email authentication failed (SMTP rejected the username/"
            "password). For Gmail, make sure you're using a 16-character "
            "App Password, not your normal account password, and that "
            "2-Step Verification is enabled. "
            f"Server said: {error.smtp_error.decode(errors='ignore') if isinstance(error.smtp_error, bytes) else error.smtp_error}"
        )

    except smtplib.SMTPConnectError as error:
        return False, f"Could not connect to {SMTPConfig.HOST}:{SMTPConfig.PORT} — {error}"

    except smtplib.SMTPException as error:
        return False, f"SMTP error ({type(error).__name__}): {error}"

    except (OSError, TimeoutError) as error:
        return False, (
            f"Could not reach the email server at "
            f"{SMTPConfig.HOST}:{SMTPConfig.PORT} — {error}. "
            f"Check SMTP_HOST/SMTP_PORT and that outbound access to "
            f"that port isn't blocked by a firewall."
        )

    except Exception as error:
        return False, f"Unexpected error ({type(error).__name__}): {error}"