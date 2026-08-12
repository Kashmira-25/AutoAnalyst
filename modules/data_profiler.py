import pandas as pd
import numpy as np


def get_dataset_profile(df):

    profile = {}

    profile["rows"] = df.shape[0]
    profile["columns"] = df.shape[1]

    profile["missing_values"] = int(df.isnull().sum().sum())
    profile["duplicate_rows"] = int(df.duplicated().sum())

    profile["numerical_columns"] = df.select_dtypes(
        include=np.number
    ).columns.tolist()

    profile["categorical_columns"] = df.select_dtypes(
        exclude=np.number
    ).columns.tolist()

    profile["column_info"] = pd.DataFrame({
        "Column": df.columns,
        "Data Type": df.dtypes.astype(str).values,
        "Missing Values": df.isnull().sum().values,
        "Unique Values": df.nunique().values
    })

    return profile