import pandas as pd


def clean_data(df):
    """
    Performs automatic, conservative cleaning of the dataset:
      - removes duplicate rows
      - imputes missing numerical values with the column median
      - imputes missing categorical values with the column mode
        (falling back to "Unknown" when no mode exists)

    Returns:
        cleaned_df, cleaning_summary
    """

    if df is None or df.empty:
        raise ValueError("Cannot clean an empty dataset.")

    original_rows = len(df)

    cleaned_df = df.copy()

    duplicates_removed = int(cleaned_df.duplicated().sum())
    cleaned_df = cleaned_df.drop_duplicates().reset_index(drop=True)

    numerical_columns = (
        cleaned_df.select_dtypes(include="number").columns.tolist()
    )

    categorical_columns = (
        cleaned_df.select_dtypes(exclude="number").columns.tolist()
    )

    for column in numerical_columns:

        if cleaned_df[column].isna().any():
            median_value = cleaned_df[column].median()
            cleaned_df[column] = cleaned_df[column].fillna(median_value)

    for column in categorical_columns:

        if cleaned_df[column].isna().any():
            mode_series = cleaned_df[column].mode(dropna=True)

            fill_value = (
                mode_series.iloc[0] if not mode_series.empty else "Unknown"
            )

            cleaned_df[column] = cleaned_df[column].fillna(fill_value)

    final_rows = len(cleaned_df)

    missing_values_after = int(cleaned_df.isna().sum().sum())

    cleaning_summary = {
        "original_rows": original_rows,
        "final_rows": final_rows,
        "duplicates_removed": duplicates_removed,
        "missing_values_after": missing_values_after,
    }

    return cleaned_df, cleaning_summary