import sqlite3
import hashlib

DB_NAME = "autoanalyst.db"


def create_database():
    """
    Creates the SQLite database and users table
    if they do not already exist.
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

    conn.commit()
    conn.close()


def hash_password(password):
    """
    Converts the password into a SHA-256 hash.
    """

    return hashlib.sha256(
        password.encode("utf-8")
    ).hexdigest()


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
            """
            INSERT INTO users (name, email, password)
            VALUES (?, ?, ?)
            """,
            (
                name.strip(),
                email.strip().lower(),
                hash_password(password)
            )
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
        """
        SELECT id, name, email
        FROM users
        WHERE email = ? AND password = ?
        """,
        (
            email.strip().lower(),
            hash_password(password)
        )
    )

    user = cursor.fetchone()

    conn.close()

    return user