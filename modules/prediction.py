import pandas as pd


def generate_predictions(model, prediction_features):
    """
    Runs the trained pipeline on new data and returns a DataFrame
    with an added "Prediction" column.
    """

    if model is None:
        raise ValueError("No trained model is available for prediction.")

    if prediction_features is None or prediction_features.empty:
        raise ValueError("No data was provided for prediction.")

    predictions = model.predict(prediction_features)

    result_df = prediction_features.copy()
    result_df["Prediction"] = predictions

    return result_df


def create_prediction_download(prediction_df):
    """
    Converts the prediction DataFrame into UTF-8 encoded CSV bytes.
    """

    if prediction_df is None or prediction_df.empty:
        raise ValueError("No predictions available to download.")

    return prediction_df.to_csv(index=False).encode("utf-8")


MAX_CATEGORICAL_OPTIONS = 30


def build_feature_input_schema(X):
    """
    Inspects the training feature set and builds a description of
    each column suitable for dynamically rendering input widgets
    for a single manual prediction.

    Returns a dict like:
        {
            "age": {"type": "numerical", "min": 18.0, "max": 70.0, "mean": 42.3},
            "city": {"type": "categorical", "options": ["NY", "LA", "SF"]},
            "notes": {"type": "text"},  # high-cardinality categorical fallback
        }
    """

    if X is None or X.empty:
        raise ValueError("Cannot build an input schema from empty features.")

    schema = {}

    for column in X.columns:

        series = X[column].dropna()

        if pd.api.types.is_numeric_dtype(X[column]):

            if series.empty:
                col_min, col_max, col_mean = 0.0, 100.0, 0.0
            else:
                col_min = float(series.min())
                col_max = float(series.max())
                col_mean = float(series.mean())

                if col_min == col_max:
                    # Avoid a degenerate zero-width numeric input.
                    col_min -= 1
                    col_max += 1

            schema[column] = {
                "type": "numerical",
                "min": col_min,
                "max": col_max,
                "mean": col_mean,
            }

        else:
            unique_values = sorted(series.astype(str).unique().tolist())

            if 0 < len(unique_values) <= MAX_CATEGORICAL_OPTIONS:
                schema[column] = {
                    "type": "categorical",
                    "options": unique_values,
                }
            else:
                # Too many distinct values for a sensible dropdown
                # (e.g. free text or an ID-like column).
                default_value = unique_values[0] if unique_values else ""
                schema[column] = {
                    "type": "text",
                    "default": default_value,
                }

    return schema


def predict_single_record(model, feature_values):
    """
    Runs the trained pipeline on a single manually-entered record.

    Args:
        model: the trained sklearn Pipeline.
        feature_values: dict mapping column name -> value.

    Returns:
        The single predicted value (scalar).
    """

    if model is None:
        raise ValueError("No trained model is available for prediction.")

    if not feature_values:
        raise ValueError("No feature values were provided.")

    record_df = pd.DataFrame([feature_values])

    prediction = model.predict(record_df)

    return prediction[0]