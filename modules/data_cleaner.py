import pandas as pd
import numpy as np


def clean_data(df):

    df = df.copy()

    # Remove duplicate rows
    df = df.drop_duplicates()

    # Convert infinite values to NaN
    df = df.replace([np.inf, -np.inf], np.nan)

    # Fill numerical missing values with median
    numerical_columns = df.select_dtypes(
        include=np.number
    ).columns

    for column in numerical_columns:
        df[column] = df[column].fillna(df[column].median())

    # Fill categorical missing values with mode
    categorical_columns = df.select_dtypes(
        exclude=np.number
    ).columns

    for column in categorical_columns:

        if df[column].isnull().any():

            mode = df[column].mode()

            if len(mode) > 0:
                df[column] = df[column].fillna(mode[0])
            else:
                df[column] = df[column].fillna("Unknown")

    return df