import secrets
import sqlite3
from datetime import datetime, timedelta, timezone

import bcrypt

DB_NAME = "autoanalyst.db"

OTP_LENGTH = 6
OTP_EXPIRY_MINUTES = 10
OTP_MAX_ATTEMPTS = 5


def create_database():
    """
    Creates the SQLite database and required tables if they do not
    already exist.
    """

    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            email TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS password_reset_otps (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            email TEXT NOT NULL,
            otp_hash TEXT NOT NULL,
            expires_at TEXT NOT NULL,
            attempts INTEGER NOT NULL DEFAULT 0,
            used INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL
        )
    """)

    conn.commit()
    conn.close()


# ---------------------------------------------------------------------
# Password hashing helpers
# ---------------------------------------------------------------------

def hash_value(value):
    """
    Hashes an arbitrary string (password or OTP) using bcrypt.
    Returns a string safe to store in SQLite.
    """

    hashed = bcrypt.hashpw(value.encode("utf-8"), bcrypt.gensalt())

    return hashed.decode("utf-8")


def hash_password(password):
    return hash_value(password)


def verify_value(value, hashed_value):
    """
    Checks a plaintext string against a stored bcrypt hash.
    """

    if not value or not hashed_value:
        return False

    try:
        return bcrypt.checkpw(value.encode("utf-8"), hashed_value.encode("utf-8"))

    except (ValueError, TypeError):
        return False


def verify_password(password, hashed_password):
    return verify_value(password, hashed_password)


# ---------------------------------------------------------------------
# User accounts
# ---------------------------------------------------------------------

def create_user(name, email, password):
    """
    Creates a new user account.

    Returns:
        (True, message) if successful
        (False, message) if unsuccessful
    """

    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()

    try:
        cursor.execute(
            "INSERT INTO users (name, email, password) VALUES (?, ?, ?)",
            (name.strip(), email.strip().lower(), hash_password(password))
        )

        conn.commit()

        return True, "Account created successfully."

    except sqlite3.IntegrityError:
        return False, "An account with this email already exists."

    finally:
        conn.close()


def authenticate_user(email, password):
    """
    Checks whether the provided login credentials are valid.

    Returns:
        (id, name, email) tuple if valid.
        None if invalid.
    """

    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()

    cursor.execute(
        "SELECT id, name, email, password FROM users WHERE email = ?",
        (email.strip().lower(),)
    )

    row = cursor.fetchone()

    conn.close()

    if row is None:
        return None

    user_id, name, user_email, stored_hash = row

    if not verify_password(password, stored_hash):
        return None

    return (user_id, name, user_email)


def get_user_by_email(email):
    """
    Returns (id, name, email) for the given email, or None if no
    account exists with that address.
    """

    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()

    cursor.execute(
        "SELECT id, name, email FROM users WHERE email = ?",
        (email.strip().lower(),)
    )

    row = cursor.fetchone()

    conn.close()

    return row


def update_user_password(email, new_password):
    """
    Updates the stored password hash for the given user email.
    """

    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()

    cursor.execute(
        "UPDATE users SET password = ? WHERE email = ?",
        (hash_password(new_password), email.strip().lower())
    )

    conn.commit()
    conn.close()


# ---------------------------------------------------------------------
# OTP-based password reset
# ---------------------------------------------------------------------

def generate_otp():
    """
    Generates a cryptographically random numeric OTP of the
    configured length, e.g. "483920" for OTP_LENGTH = 6.
    """

    lower_bound = 10 ** (OTP_LENGTH - 1)
    upper_bound = (10 ** OTP_LENGTH) - 1

    otp_value = secrets.randbelow(upper_bound - lower_bound + 1) + lower_bound

    return str(otp_value)


def create_password_reset_otp(email):
    """
    Generates a new OTP for the given email, invalidates any
    previous unused OTPs for that email, and stores the new one
    (hashed) with an expiry timestamp.

    Returns:
        The plaintext OTP (to be emailed) if the account exists.
        None if no account exists with that email.
    """

    normalized_email = email.strip().lower()

    user = get_user_by_email(normalized_email)

    if user is None:
        return None

    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()

    # Invalidate any previous unused OTPs for this email so only the
    # most recent code is ever valid.
    cursor.execute(
        "UPDATE password_reset_otps SET used = 1 WHERE email = ? AND used = 0",
        (normalized_email,)
    )

    otp = generate_otp()

    now = datetime.now(timezone.utc)
    expires_at = now + timedelta(minutes=OTP_EXPIRY_MINUTES)

    cursor.execute(
        """
        INSERT INTO password_reset_otps (
            email, otp_hash, expires_at, attempts, used, created_at
        )
        VALUES (?, ?, ?, 0, 0, ?)
        """,
        (
            normalized_email,
            hash_value(otp),
            expires_at.isoformat(),
            now.isoformat(),
        )
    )

    conn.commit()
    conn.close()

    return otp


def verify_password_reset_otp(email, otp):
    """
    Verifies an OTP for the given email without consuming it.

    Returns:
        (True, message, otp_id) if the OTP is valid and not expired.
        (False, message, None) describing why verification failed.
    """

    normalized_email = email.strip().lower()

    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT id, otp_hash, expires_at, attempts, used
        FROM password_reset_otps
        WHERE email = ?
        ORDER BY created_at DESC
        LIMIT 1
        """,
        (normalized_email,)
    )

    row = cursor.fetchone()

    if row is None:
        conn.close()
        return False, "No verification code was requested for this email.", None

    otp_id, otp_hash, expires_at, attempts, used = row

    if used:
        conn.close()
        return False, "This code has already been used. Please request a new one.", None

    if attempts >= OTP_MAX_ATTEMPTS:
        conn.close()
        return False, "Too many incorrect attempts. Please request a new code.", None

    if datetime.now(timezone.utc) > datetime.fromisoformat(expires_at):
        conn.close()
        return False, "This code has expired. Please request a new one.", None

    if not verify_value(otp, otp_hash):
        cursor.execute(
            "UPDATE password_reset_otps SET attempts = attempts + 1 WHERE id = ?",
            (otp_id,)
        )
        conn.commit()
        conn.close()
        return False, "Incorrect verification code.", None

    conn.close()

    return True, "Verification code is valid.", otp_id


def reset_password_with_otp(email, otp, new_password):
    """
    Verifies the OTP and, if valid, updates the user's password and
    marks that specific OTP as used so it cannot be reused.

    Returns:
        (True, message) if the password was reset successfully.
        (False, message) if verification failed.
    """

    normalized_email = email.strip().lower()

    is_valid, message, otp_id = verify_password_reset_otp(normalized_email, otp)

    if not is_valid:
        return False, message

    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()

    cursor.execute(
        "UPDATE password_reset_otps SET used = 1 WHERE id = ?",
        (otp_id,)
    )

    conn.commit()
    conn.close()

    update_user_password(normalized_email, new_password)

    return True, "Password has been reset successfully."