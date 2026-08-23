import os

import joblib
import pandas as pd
import streamlit as st

from database import create_database
from auth import login_page

from modules.data_loader import load_dataset
from modules.data_profiler import get_dataset_profile
from modules.data_cleaner import clean_data

from modules.target_detector import (
    detect_target,
    detect_problem_type,
    get_target_suggestions,
)

from modules.model_training import train_models

from modules.visualization import (
    numerical_plot,
    categorical_plot,
    correlation_plot,
    box_plot,
    scatter_plot,
)

from modules.analysis_report import generate_analysis_report

from modules.prediction import (
    generate_predictions,
    create_prediction_download,
    build_feature_input_schema,
    predict_single_record,
)


MODELS_DIR = "saved_models"


def get_model_path(user_id):
    """
    Returns a model file path unique to the given user, so
    concurrent users never read or overwrite each other's
    trained models.
    """

    os.makedirs(MODELS_DIR, exist_ok=True)

    return os.path.join(MODELS_DIR, f"user_{user_id}_model.pkl")


st.set_page_config(
    page_title="AutoAnalyst",
    page_icon="\u25c8",
    layout="wide",
    initial_sidebar_state="expanded",
)


create_database()


# ---------------------------------------------------------------------
# Session state initialization
# ---------------------------------------------------------------------

DEFAULT_STATE = {
    "logged_in": False,
    "analysis_complete": False,
    "best_model": None,
    "model_results": None,
    "best_model_name": None,
    "problem_type": None,
    "target_column": None,
    "profile": None,
    "cleaning_summary": None,
    "cleaned_df": None,
    "feature_schema": None,
}

for key, default_value in DEFAULT_STATE.items():
    if key not in st.session_state:
        st.session_state[key] = default_value


if not st.session_state.logged_in:
    login_page()
    st.stop()


# ---------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------

with st.sidebar:

    st.markdown("### \u25c8 AutoAnalyst")
    st.caption("Automated ML & Data Intelligence")

    st.divider()

    page = st.radio(
        "WORKSPACE",
        ["Dashboard", "Data Analysis", "Machine Learning", "Predictions"],
    )

    st.divider()

    st.subheader("Account")
    st.write(f"\U0001F464 {st.session_state.user_name}")
    st.caption(st.session_state.user_email)

    if st.button("Sign Out", use_container_width=True):
        st.session_state.logged_in = False
        st.session_state.pop("user_name", None)
        st.session_state.pop("user_email", None)
        st.session_state.pop("user_id", None)
        st.rerun()


MODEL_PATH = get_model_path(st.session_state.user_id)


st.title(f"Welcome back, {st.session_state.user_name}")
st.caption("Data Intelligence Workspace")


# ---------------------------------------------------------------------
# Workflow stepper
# ---------------------------------------------------------------------

WORKFLOW_STEPS = ["Dashboard", "Data Analysis", "Machine Learning", "Predictions"]
STEP_LABELS = ["Upload & Explore", "Clean & Visualize", "Train Models", "Predict"]

current_step_index = WORKFLOW_STEPS.index(page)

st.progress((current_step_index + 1) / len(WORKFLOW_STEPS))

stepper_cols = st.columns(len(WORKFLOW_STEPS))

for i, (col, label) in enumerate(zip(stepper_cols, STEP_LABELS)):

    if i < current_step_index:
        icon = "\u2705"
    elif i == current_step_index:
        icon = "\U0001F535"
    else:
        icon = "\u26AA"

    col.markdown(f"{icon} **{label}**")

st.divider()


# ---------------------------------------------------------------------
# Dataset upload (shared across all pages)
# ---------------------------------------------------------------------

st.subheader("Upload Dataset")
st.write(
    "Upload a CSV or Excel dataset to begin automated "
    "data analysis and machine learning."
)

uploaded_file = st.file_uploader(
    "Upload CSV or Excel Dataset",
    type=["csv", "xlsx"],
    key="main_dataset",
)

if uploaded_file is None:
    st.info("Upload a dataset to start analyzing your data.")
    st.stop()

try:
    df = load_dataset(uploaded_file)

except Exception as error:
    st.error(str(error))
    st.stop()

st.success(f"Dataset loaded successfully: {uploaded_file.name}")

try:
    profile = get_dataset_profile(df)

except Exception as error:
    st.error(f"Unable to analyze dataset: {error}")
    st.stop()


# ---------------------------------------------------------------------
# Dashboard
# ---------------------------------------------------------------------

if page == "Dashboard":

    st.header("\U0001F4CA Dataset Dashboard")

    with st.container(border=True):
        st.subheader("Dataset Health")
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Rows", f"{profile['rows']:,}")
        col2.metric("Columns", f"{profile['columns']:,}")
        col3.metric("Missing Values", f"{profile['missing_values']:,}")
        col4.metric("Duplicate Rows", f"{profile['duplicate_rows']:,}")

    st.subheader("Dataset Preview")
    st.dataframe(df.head(10), use_container_width=True)

    st.subheader("Column Information")
    st.dataframe(profile["column_info"], use_container_width=True)

    col1, col2 = st.columns(2)

    with col1:
        with st.container(border=True):
            st.subheader("Numerical Features")
            if profile["numerical_columns"]:
                for column in profile["numerical_columns"]:
                    st.write(f"\u2022 {column}")
            else:
                st.caption("None detected.")

    with col2:
        with st.container(border=True):
            st.subheader("Categorical Features")
            if profile["categorical_columns"]:
                for column in profile["categorical_columns"]:
                    st.write(f"\u2022 {column}")
            else:
                st.caption("None detected.")

    if not profile["numerical_summary"].empty:
        st.subheader("Numerical Statistics")
        st.dataframe(profile["numerical_summary"], use_container_width=True)


# ---------------------------------------------------------------------
# Data Analysis
# ---------------------------------------------------------------------

elif page == "Data Analysis":

    st.header("\U0001F50D Automated Data Analysis")

    if st.button(
        "\U0001F9F9 Run Automatic Data Cleaning",
        type="primary",
        use_container_width=True,
    ):
        try:
            cleaned_df, cleaning_summary = clean_data(df)
            st.session_state.cleaned_df = cleaned_df
            st.session_state.cleaning_summary = cleaning_summary

        except Exception as error:
            st.error(f"Cleaning failed: {error}")

    if st.session_state.cleaned_df is not None:

        cleaned_df = st.session_state.cleaned_df
        cleaning_summary = st.session_state.cleaning_summary

        st.success("Automatic data cleaning completed.")

        with st.container(border=True):
            st.subheader("Cleaning Summary")
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Original Rows", f"{cleaning_summary['original_rows']:,}")
            col2.metric("Final Rows", f"{cleaning_summary['final_rows']:,}")
            col3.metric(
                "Duplicates Removed",
                f"{cleaning_summary['duplicates_removed']:,}",
            )
            col4.metric(
                "Missing Values After",
                f"{cleaning_summary['missing_values_after']:,}",
            )

        st.subheader("Cleaned Dataset")
        st.dataframe(cleaned_df.head(20), use_container_width=True)

        cleaned_csv = cleaned_df.to_csv(index=False).encode("utf-8")

        st.download_button(
            "\u2B07\uFE0F Download Cleaned Dataset",
            cleaned_csv,
            "AutoAnalyst_Cleaned_Dataset.csv",
            "text/csv",
            use_container_width=True,
        )

    st.divider()
    st.subheader("\U0001F4C8 Visual Analysis")

    numerical_columns = df.select_dtypes(include="number").columns.tolist()
    categorical_columns = df.select_dtypes(exclude="number").columns.tolist()

    if numerical_columns:
        selected_num = st.selectbox("Select numerical feature", numerical_columns)
        fig = numerical_plot(df, selected_num)
        st.plotly_chart(fig, use_container_width=True)

    if categorical_columns:
        selected_cat = st.selectbox("Select categorical feature", categorical_columns)
        fig = categorical_plot(df, selected_cat)
        st.plotly_chart(fig, use_container_width=True)

    if numerical_columns:
        st.subheader("\U0001F4E6 Outlier Analysis")
        box_column = st.selectbox(
            "Select feature for outlier analysis", numerical_columns
        )
        fig = box_plot(df, box_column)
        st.plotly_chart(fig, use_container_width=True)

    if len(numerical_columns) >= 2:
        st.subheader("\U0001F517 Feature Relationship")

        col1, col2 = st.columns(2)

        with col1:
            x_column = st.selectbox("X-axis", numerical_columns)

        with col2:
            y_column = st.selectbox("Y-axis", numerical_columns, index=1)

        if x_column != y_column:
            fig = scatter_plot(df, x_column, y_column)
            st.plotly_chart(fig, use_container_width=True)

    if len(numerical_columns) >= 2:
        st.subheader("\U0001F525 Correlation Analysis")
        fig = correlation_plot(df)

        if fig is not None:
            st.plotly_chart(fig, use_container_width=True)


# ---------------------------------------------------------------------
# Machine Learning
# ---------------------------------------------------------------------

elif page == "Machine Learning":

    st.header("\U0001F916 Machine Learning Studio")
    st.write(
        "Automatically detect the problem type, train multiple "
        "models and select the best performer."
    )

    try:
        suggested_target = detect_target(df)

    except Exception:
        suggested_target = df.columns[-1]

    st.info(f"AutoAnalyst suggests **{suggested_target}** as the target column.")

    target_options = list(df.columns)

    target_column = st.selectbox(
        "Target Column",
        target_options,
        index=target_options.index(suggested_target),
    )

    suggestions = get_target_suggestions(df)

    if suggestions:
        with st.expander("View automatic target suggestions"):
            st.dataframe(
                pd.DataFrame(suggestions),
                use_container_width=True,
                hide_index=True,
            )

    try:
        detected_problem_type = detect_problem_type(df[target_column])
        badge_color = "blue" if detected_problem_type == "Classification" else "violet"
        st.badge(detected_problem_type, icon="\U0001F3AF", color=badge_color)

    except Exception as error:
        st.error(str(error))
        st.stop()

    if st.button(
        "\U0001F680 Train & Compare Models",
        type="primary",
        use_container_width=True,
    ):

        X = df.drop(columns=[target_column])
        y = df[target_column]

        with st.status(
            "AutoAnalyst is preprocessing data and training multiple models...",
            expanded=True,
        ) as status_box:

            def _on_progress(model_name, step):
                if step == "training":
                    st.write(f"\U0001F504 Training {model_name}...")
                elif step == "done":
                    st.write(f"\u2705 {model_name} complete")
                elif step == "failed":
                    st.write(f"\u26A0\uFE0F {model_name} failed, skipping")

            try:
                (
                    best_model,
                    best_model_name,
                    results,
                    X_test,
                    y_test,
                    predictions,
                ) = train_models(
                    X, y, detected_problem_type, progress_callback=_on_progress
                )

                st.session_state.best_model = best_model
                st.session_state.model_results = results
                st.session_state.best_model_name = best_model_name
                st.session_state.problem_type = detected_problem_type
                st.session_state.target_column = target_column
                st.session_state.analysis_complete = True

                try:
                    st.session_state.feature_schema = build_feature_input_schema(X)
                except Exception:
                    st.session_state.feature_schema = None

                joblib.dump(best_model, MODEL_PATH)

                status_box.update(
                    label=f"\U0001F3C6 Best model: {best_model_name}",
                    state="complete",
                    expanded=False,
                )

                st.toast(f"Training complete — {best_model_name} selected!", icon="\U0001F3C6")

            except Exception as error:
                status_box.update(
                    label="Model training failed", state="error", expanded=True
                )
                st.error(f"Model training failed: {error}")

    if st.session_state.model_results is not None:

        st.subheader("\U0001F4CA Model Comparison")
        st.dataframe(
            st.session_state.model_results,
            use_container_width=True,
            hide_index=True,
        )

        st.subheader("\U0001F3C6 Selected Model")
        st.badge(
            st.session_state.best_model_name, icon="\U0001F3C6", color="green"
        )

        if os.path.exists(MODEL_PATH):
            with open(MODEL_PATH, "rb") as model_file:
                st.download_button(
                    "\u2B07\uFE0F Download Best Model",
                    model_file,
                    "AutoAnalyst_Best_Model.pkl",
                    "application/octet-stream",
                    use_container_width=True,
                )

        if st.session_state.cleaning_summary is not None:
            report = generate_analysis_report(
                profile,
                st.session_state.cleaning_summary,
                st.session_state.problem_type,
                st.session_state.target_column,
                st.session_state.model_results,
                st.session_state.best_model_name,
            )

            st.download_button(
                "\U0001F4C4 Download Complete Analysis Report",
                report,
                "AutoAnalyst_Analysis_Report.txt",
                "text/plain",
                use_container_width=True,
            )
        else:
            st.info(
                "Run automatic data cleaning on the Data Analysis page "
                "to enable the full analysis report."
            )

        # ---------------------------------------------------------
        # Quick Predict: manually enter feature values and get an
        # instant prediction from the trained model, without
        # needing to upload a whole file.
        # ---------------------------------------------------------

        if st.session_state.feature_schema:

            st.divider()
            st.subheader("\U0001F52E Quick Predict")
            st.caption(
                "Enter values for each feature below to get an instant "
                "prediction from the trained model."
            )

            with st.form("quick_predict_form", clear_on_submit=False):

                feature_values = {}

                for column, spec in st.session_state.feature_schema.items():

                    if spec["type"] == "numerical":
                        feature_values[column] = st.number_input(
                            column,
                            min_value=spec["min"],
                            max_value=spec["max"],
                            value=spec["mean"],
                            key=f"quick_predict_{column}",
                        )

                    elif spec["type"] == "categorical":
                        feature_values[column] = st.selectbox(
                            column,
                            spec["options"],
                            key=f"quick_predict_{column}",
                        )

                    else:
                        feature_values[column] = st.text_input(
                            column,
                            value=spec["default"],
                            key=f"quick_predict_{column}",
                        )

                predict_clicked = st.form_submit_button(
                    "\U0001F52E Predict", type="primary", use_container_width=True
                )

                if predict_clicked:

                    try:
                        result = predict_single_record(
                            st.session_state.best_model, feature_values
                        )

                        if isinstance(result, float):
                            result_display = f"{result:,.4f}".rstrip("0").rstrip(".")
                        else:
                            result_display = result

                        st.success(
                            f"Predicted {st.session_state.target_column}: "
                            f"**{result_display}**"
                        )

                    except Exception as error:
                        st.error(f"Prediction failed: {error}")


# ---------------------------------------------------------------------
# Predictions
# ---------------------------------------------------------------------

elif page == "Predictions":

    st.header("\U0001F52E Prediction Studio")
    st.write(
        "Upload unseen data and generate predictions using the "
        "automatically selected model."
    )

    model = st.session_state.get("best_model")

    if model is None and os.path.exists(MODEL_PATH):
        try:
            model = joblib.load(MODEL_PATH)
            st.session_state.best_model = model

        except Exception as error:
            st.error(f"Could not load saved model: {error}")
            model = None

    if model is None:
        st.warning("No trained model is available yet.")
        st.info(
            "Go to Machine Learning \u2192 select your target \u2192 "
            "Train & Compare Models."
        )

    else:
        with st.container(border=True):
            st.subheader("Active Model")
            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Model", st.session_state.get("best_model_name") or "Trained Model"
            )
            col2.metric(
                "Problem Type", st.session_state.get("problem_type") or "Unknown"
            )
            col3.metric(
                "Target", st.session_state.get("target_column") or "Unknown"
            )

        st.divider()

        prediction_file = st.file_uploader(
            "Upload CSV or Excel file for prediction",
            type=["csv", "xlsx"],
            key="prediction_dataset",
        )

        if prediction_file is not None:

            try:
                new_data = load_dataset(prediction_file)

            except Exception as error:
                st.error(f"Could not read prediction dataset: {error}")
                st.stop()

            st.success(f"Prediction dataset loaded: {prediction_file.name}")

            st.subheader("\U0001F50D Prediction Data Preview")
            st.dataframe(new_data.head(10), use_container_width=True)

            target_column = st.session_state.get("target_column")

            prediction_features = new_data.copy()

            if target_column and target_column in prediction_features.columns:
                prediction_features = prediction_features.drop(columns=[target_column])
                st.info(
                    f"Target column '{target_column}' was automatically removed."
                )

            st.subheader("\u2699\uFE0F Prediction Features")
            st.write(
                f"Using {prediction_features.shape[1]} features for prediction."
            )

            if st.button(
                "\U0001F52E Generate Predictions",
                type="primary",
                use_container_width=True,
            ):
                try:
                    with st.spinner("Generating predictions..."):
                        prediction_df = generate_predictions(model, prediction_features)

                    st.success("Predictions generated successfully!")

                    st.subheader("\U0001F4CA Prediction Results")
                    st.dataframe(prediction_df, use_container_width=True)

                    prediction_csv = create_prediction_download(prediction_df)

                    st.download_button(
                        "\u2B07\uFE0F Download Predictions",
                        prediction_csv,
                        "AutoAnalyst_Predictions.csv",
                        "text/csv",
                        use_container_width=True,
                    )

                except Exception as error:
                    st.error(f"Prediction failed: {error}")