import os

from dotenv import load_dotenv

# Load the .env file that sits next to THIS file, regardless of the
# current working directory the app was launched from. Using a bare
# load_dotenv() here is a common source of "my SMTP settings aren't
# being picked up" bugs, because its search path depends on where
# the process was started, not where config.py lives.
_ENV_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
load_dotenv(dotenv_path=_ENV_PATH)


def _clean(value):
    """
    Strips accidental leading/trailing whitespace and surrounding
    quote characters that are easy to introduce when copy-pasting
    values (especially App Passwords) into a .env file.
    """

    if value is None:
        return ""

    return value.strip().strip('"').strip("'")


class SMTPConfig:
    """
    SMTP configuration loaded from environment variables (or a .env
    file placed next to config.py). See .env.example for the
    variables this expects.
    """

    HOST = _clean(os.environ.get("SMTP_HOST", "smtp.gmail.com"))
    _PORT_RAW = _clean(os.environ.get("SMTP_PORT", "587"))
    PORT = int(_PORT_RAW) if _PORT_RAW.isdigit() else 587

    USERNAME = _clean(os.environ.get("SMTP_USERNAME", ""))

    # Gmail App Passwords are displayed with spaces ("abcd efgh ijkl
    # mnop"); Gmail's SMTP server accepts them with or without spaces,
    # but we strip them here to avoid confusion with other providers
    # that are stricter about the exact string.
    PASSWORD = _clean(os.environ.get("SMTP_PASSWORD", "")).replace(" ", "")

    FROM_EMAIL = _clean(os.environ.get("SMTP_FROM_EMAIL", "")) or USERNAME
    FROM_NAME = _clean(os.environ.get("SMTP_FROM_NAME", "AutoAnalyst"))
    USE_TLS = _clean(os.environ.get("SMTP_USE_TLS", "true")).lower() == "true"

    @classmethod
    def is_configured(cls):
        """
        Returns True if enough SMTP settings are present to
        plausibly attempt sending an email.
        """

        return bool(cls.HOST and cls.USERNAME and cls.PASSWORD and cls.FROM_EMAIL)

    @classmethod
    def env_file_found(cls):
        """
        Returns True if a .env file was actually found next to
        config.py (useful for diagnosing "it's not working").
        """

        return os.path.isfile(_ENV_PATH)

    @classmethod
    def env_file_path(cls):
        return _ENV_PATH