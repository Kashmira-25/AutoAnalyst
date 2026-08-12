import pandas as pd


def generate_predictions(model, prediction_features):
    """
    Runs the trained pipeline (preprocessing + model) on new,
    unseen data and returns a DataFrame that preserves the
    original rows with an added "Prediction" column.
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
    Converts the prediction DataFrame into UTF-8 encoded CSV bytes
    suitable for st.download_button.
    """

    if prediction_df is None or prediction_df.empty:
        raise ValueError("No predictions available to download.")

    return prediction_df.to_csv(index=False).encode("utf-8")