from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_preprocessor(X):
    """
    Builds a sklearn ColumnTransformer that handles both numerical
    and categorical features so it can be safely reused inside a
    training pipeline and later applied to unseen prediction data.

    Numerical features: median imputation + standard scaling.
    Categorical features: most-frequent imputation +
        OneHotEncoder(handle_unknown="ignore").
    """

    if X is None or X.empty:
        raise ValueError("Cannot build a preprocessor on empty features.")

    numerical_columns = X.select_dtypes(include="number").columns.tolist()

    categorical_columns = X.select_dtypes(exclude="number").columns.tolist()

    transformers = []

    if numerical_columns:

        numerical_pipeline = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])

        transformers.append(
            ("numerical", numerical_pipeline, numerical_columns)
        )

    if categorical_columns:

        categorical_pipeline = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False)
            ),
        ])

        transformers.append(
            ("categorical", categorical_pipeline, categorical_columns)
        )

    if not transformers:
        raise ValueError(
            "No numerical or categorical columns were found to build "
            "a preprocessor from."
        )

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop"
    )

    return preprocessor