import pandas as pd


def get_dataset_profile(df):
    """
    Builds a profile summary for the given DataFrame.

    Returns a dictionary with:
        rows, columns, missing_values, duplicate_rows,
        column_info, numerical_columns, categorical_columns,
        numerical_summary
    """

    if df is None or df.empty:
        raise ValueError("Cannot profile an empty dataset.")

    rows, columns = df.shape

    missing_values = int(df.isna().sum().sum())

    duplicate_rows = int(df.duplicated().sum())

    numerical_columns = (
        df.select_dtypes(include="number").columns.tolist()
    )

    categorical_columns = (
        df.select_dtypes(exclude="number").columns.tolist()
    )

    column_info = pd.DataFrame({
        "Column": df.columns,
        "Data Type": [str(dtype) for dtype in df.dtypes],
        "Missing Values": df.isna().sum().values,
        "Missing %": (
            (df.isna().sum() / max(len(df), 1)) * 100
        ).round(2).values,
        "Unique Values": [df[col].nunique() for col in df.columns],
    })

    if numerical_columns:
        numerical_summary = df[numerical_columns].describe().T
        numerical_summary = numerical_summary.round(4)
        numerical_summary.insert(0, "Column", numerical_summary.index)
        numerical_summary = numerical_summary.reset_index(drop=True)

    else:
        numerical_summary = pd.DataFrame()

    profile = {
        "rows": rows,
        "columns": columns,
        "missing_values": missing_values,
        "duplicate_rows": duplicate_rows,
        "column_info": column_info,
        "numerical_columns": numerical_columns,
        "categorical_columns": categorical_columns,
        "numerical_summary": numerical_summary,
    }

    return profile