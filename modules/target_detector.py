import pandas as pd

TARGET_NAME_HINTS = [
    "target", "label", "class", "outcome", "output",
    "result", "y", "price", "score", "churn", "default",
    "sales", "revenue", "diagnosis", "survived", "risk",
]


def detect_target(df):
    """
    Suggests the most likely target column using a combination of
    heuristics rather than blindly assuming the last column:

      1. Column name matches common target-like keywords.
      2. Prefer columns with a moderate number of unique values
         relative to the dataset (not an ID-like column, not a
         constant column).
      3. Fall back to the last column if nothing else stands out.
    """

    if df is None or df.empty:
        raise ValueError("Cannot detect a target on an empty dataset.")

    candidates = []

    for column in df.columns:

        col_lower = str(column).lower()
        n_unique = df[column].nunique(dropna=True)
        n_rows = len(df)

        if n_unique <= 1:
            continue

        if n_unique == n_rows and n_rows > 20:
            # Looks like a unique identifier column, skip it.
            continue

        score = 0

        for hint in TARGET_NAME_HINTS:
            if hint in col_lower:
                score += 10
                break

        unique_ratio = n_unique / max(n_rows, 1)

        if unique_ratio < 0.5:
            score += 3

        if df[column].dtype == object or str(df[column].dtype) == "category":
            score += 1

        candidates.append((column, score))

    if not candidates:
        return df.columns[-1]

    candidates.sort(key=lambda item: item[1], reverse=True)

    return candidates[0][0]


def detect_problem_type(target_series):
    """
    Determines whether the target column represents a
    Classification or Regression problem.

    Returns exactly "Classification" or "Regression".
    """

    if target_series is None or target_series.dropna().empty:
        raise ValueError("Target column has no usable values.")

    series = target_series.dropna()

    n_unique = series.nunique()

    is_numeric = pd.api.types.is_numeric_dtype(series)

    if not is_numeric:
        return "Classification"

    if n_unique <= 15 and (n_unique / max(len(series), 1)) < 0.05:
        return "Classification"

    if n_unique <= 2:
        return "Classification"

    return "Regression"


def get_target_suggestions(df):
    """
    Returns a list of dictionaries describing candidate target
    columns and why they might be good (or poor) targets, useful
    for displaying a ranked table in the UI.
    """

    if df is None or df.empty:
        return []

    suggestions = []

    for column in df.columns:

        n_unique = df[column].nunique(dropna=True)
        n_rows = len(df)

        try:
            problem_type = detect_problem_type(df[column])

        except Exception:
            problem_type = "Unknown"

        suggestions.append({
            "Column": column,
            "Data Type": str(df[column].dtype),
            "Unique Values": n_unique,
            "Likely Problem Type": problem_type,
        })

    return suggestions