import pandas as pd


def load_dataset(uploaded_file):
    """
    Loads a CSV or Excel file uploaded through Streamlit into a
    pandas DataFrame, handling common encoding issues.

    Args:
        uploaded_file: A Streamlit UploadedFile object.

    Returns:
        pandas.DataFrame

    Raises:
        ValueError: if the file type is unsupported or the file
            cannot be parsed.
    """

    if uploaded_file is None:
        raise ValueError("No file was provided.")

    filename = uploaded_file.name.lower()

    try:
        if filename.endswith(".csv"):
            df = _read_csv_with_fallback(uploaded_file)

        elif filename.endswith(".xlsx") or filename.endswith(".xls"):
            uploaded_file.seek(0)
            df = pd.read_excel(uploaded_file)

        else:
            raise ValueError(
                "Unsupported file type. Please upload a CSV or XLSX file."
            )

    except ValueError:
        raise

    except Exception as error:
        raise ValueError(f"Could not read the uploaded file: {error}")

    if df is None or df.empty:
        raise ValueError("The uploaded file does not contain any data.")

    df.columns = [str(col).strip() for col in df.columns]

    return df


def _read_csv_with_fallback(uploaded_file):
    """
    Attempts to read a CSV using a series of common encodings and
    delimiter detection, falling back gracefully.
    """

    encodings = ["utf-8", "utf-8-sig", "latin1", "cp1252"]

    last_error = None

    for encoding in encodings:

        try:
            uploaded_file.seek(0)

            df = pd.read_csv(
                uploaded_file,
                encoding=encoding,
                sep=None,
                engine="python"
            )

            return df

        except Exception as error:
            last_error = error
            continue

    raise ValueError(
        f"Unable to parse CSV file with common encodings: {last_error}"
    )