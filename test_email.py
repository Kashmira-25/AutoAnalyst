"""
Standalone SMTP test script — run this directly to debug why
verification emails aren't sending, without going through Streamlit.

Usage:
    python test_email.py your-email@example.com

This prints exactly what config.py loaded (with the password
masked) and the precise success/failure result from send_otp_email,
including the real SMTP error message.
"""

import sys

from config import SMTPConfig
from email_service import send_otp_email


def masked(value, keep=2):
    if not value:
        return "(empty)"

    if len(value) <= keep:
        return "*" * len(value)

    return value[:keep] + "*" * (len(value) - keep)


def main():

    if len(sys.argv) != 2:
        print("Usage: python test_email.py your-email@example.com")
        sys.exit(1)

    recipient = sys.argv[1]

    print("=" * 60)
    print("AutoAnalyst SMTP Configuration Check")
    print("=" * 60)
    print(f".env file expected at: {SMTPConfig.env_file_path()}")
    print(f".env file found:       {SMTPConfig.env_file_found()}")
    print(f"SMTP_HOST:              {SMTPConfig.HOST!r}")
    print(f"SMTP_PORT:              {SMTPConfig.PORT!r}")
    print(f"SMTP_USERNAME:          {SMTPConfig.USERNAME!r}")
    print(f"SMTP_PASSWORD:          {masked(SMTPConfig.PASSWORD)} "
          f"(length {len(SMTPConfig.PASSWORD)})")
    print(f"SMTP_FROM_EMAIL:        {SMTPConfig.FROM_EMAIL!r}")
    print(f"SMTP_FROM_NAME:         {SMTPConfig.FROM_NAME!r}")
    print(f"SMTP_USE_TLS:           {SMTPConfig.USE_TLS!r}")
    print(f"is_configured():        {SMTPConfig.is_configured()}")
    print("=" * 60)

    if not SMTPConfig.env_file_found():
        print(
            "\n⚠️  No .env file was found at the path above. Copy "
            ".env.example to .env in the SAME folder as config.py "
            "and fill in your real SMTP credentials.\n"
        )

    if not SMTPConfig.is_configured():
        print(
            "⚠️  SMTP is not fully configured (one or more required "
            "values are empty). Fix your .env file and re-run this "
            "script.\n"
        )
        sys.exit(1)

    print(f"\nSending a test verification code to: {recipient}\n")

    success, message = send_otp_email(recipient, "Test User", "123456")

    print("=" * 60)
    if success:
        print(f"✅ SUCCESS: {message}")
        print("Check the recipient's inbox (and spam folder).")
    else:
        print(f"❌ FAILED: {message}")
    print("=" * 60)


if __name__ == "__main__":
    main()