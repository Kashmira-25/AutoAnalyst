import streamlit as st
import pandas as pd
import joblib

from modules.data_profiler import get_dataset_profile
from modules.data_cleaner import clean_data
from modules.model_selector import detect_problem_type
from modules.model_training import train_models
from modules.visualization import (
    numerical_plot,
    categorical_plot,
    correlation_plot
)


st.set_page_config(
    page_title="AutoAnalyst",
    page_icon="📊",
    layout="wide"
)


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.title("📊 AutoAnalyst")

st.subheader(
    "Automated Machine Learning & Data Analysis Platform"
)

st.write(
    "Upload a dataset and AutoAnalyst automatically "
    "profiles, cleans, visualizes and applies machine "
    "learning models to the data."
)


# --------------------------------------------------
# FILE UPLOAD
# --------------------------------------------------

uploaded_file = st.file_uploader(
    "Upload Dataset",
    type=["csv", "xlsx"]
)


if uploaded_file is not None:

    try:

        # Read dataset
        if uploaded_file.name.endswith(".csv"):
            df = pd.read_csv(uploaded_file)

        else:
            df = pd.read_excel(uploaded_file)


        st.success(
            f"Successfully loaded {uploaded_file.name}"
        )


        # --------------------------------------------------
        # DATA PROFILING
        # --------------------------------------------------

        profile = get_dataset_profile(df)


        st.header("📋 Dataset Overview")


        col1, col2, col3, col4 = st.columns(4)


        col1.metric(
            "Rows",
            profile["rows"]
        )

        col2.metric(
            "Columns",
            profile["columns"]
        )

        col3.metric(
            "Missing Values",
            profile["missing_values"]
        )

        col4.metric(
            "Duplicate Rows",
            profile["duplicate_rows"]
        )


        # --------------------------------------------------
        # TABS
        # --------------------------------------------------

        tab1, tab2, tab3, tab4 = st.tabs([
            "🔍 Overview",
            "🧹 Cleaning",
            "📊 Visualization",
            "🤖 Machine Learning"
        ])


        # ==================================================
        # OVERVIEW TAB
        # ==================================================

        with tab1:

            st.subheader("Dataset Preview")

            st.dataframe(
                df.head(10),
                use_container_width=True
            )


            st.subheader("Column Information")

            st.dataframe(
                profile["column_info"],
                use_container_width=True
            )


            col1, col2 = st.columns(2)


            with col1:

                st.subheader(
                    "Numerical Features"
                )

                for column in profile[
                    "numerical_columns"
                ]:

                    st.write(
                        "•",
                        column
                    )


            with col2:

                st.subheader(
                    "Categorical Features"
                )

                for column in profile[
                    "categorical_columns"
                ]:

                    st.write(
                        "•",
                        column
                    )


        # ==================================================
        # CLEANING TAB
        # ==================================================

        with tab2:

            st.subheader(
                "Automated Data Cleaning"
            )


            cleaned_df = clean_data(df)


            removed_duplicates = (
                len(df) - len(cleaned_df)
            )


            st.write(
                f"Duplicate rows removed: "
                f"**{removed_duplicates}**"
            )


            remaining_missing = int(
                cleaned_df.isnull().sum().sum()
            )


            st.write(
                f"Remaining missing values: "
                f"**{remaining_missing}**"
            )


            st.success(
                "Automated cleaning completed."
            )


            st.subheader(
                "Cleaned Dataset"
            )


            st.dataframe(
                cleaned_df.head(10),
                use_container_width=True
            )


            csv = cleaned_df.to_csv(
                index=False
            ).encode("utf-8")


            st.download_button(
                "⬇️ Download Cleaned Dataset",
                csv,
                "cleaned_dataset.csv",
                "text/csv"
            )


        # ==================================================
        # VISUALIZATION TAB
        # ==================================================

        with tab3:

            st.subheader(
                "📊 Automated Data Visualization"
            )


            numerical_columns = (
                df.select_dtypes(
                    include="number"
                ).columns.tolist()
            )


            categorical_columns = (
                df.select_dtypes(
                    exclude="number"
                ).columns.tolist()
            )


            if numerical_columns:

                selected_num = st.selectbox(
                    "Select numerical column",
                    numerical_columns
                )


                fig = numerical_plot(
                    df,
                    selected_num
                )


                st.pyplot(fig)


            if categorical_columns:

                selected_cat = st.selectbox(
                    "Select categorical column",
                    categorical_columns
                )


                fig = categorical_plot(
                    df,
                    selected_cat
                )


                st.pyplot(fig)


            if len(numerical_columns) >= 2:

                st.subheader(
                    "Correlation Analysis"
                )


                fig = correlation_plot(df)

                st.pyplot(fig)


        # ==================================================
        # MACHINE LEARNING TAB
        # ==================================================

        with tab4:

            st.subheader(
                "🤖 Automated Machine Learning"
            )


            st.write(
                "Select the target column that you "
                "want the model to predict."
            )


            target_column = st.selectbox(
                "Target Column",
                df.columns
            )


            if st.button(
                "🚀 Train Models"
            ):

                X = df.drop(
                    columns=[target_column]
                )

                y = df[target_column]


                problem_type = detect_problem_type(
                    y
                )


                st.info(
                    f"Detected Problem Type: "
                    f"**{problem_type}**"
                )


                with st.spinner(
                    "Training and comparing models..."
                ):

                    (
                        best_model,
                        best_model_name,
                        results,
                        X_test,
                        y_test
                    ) = train_models(
                        X,
                        y,
                        problem_type
                    )


                if best_model is None:

                    st.error(
                        "Unable to train the models. "
                        "Please check your dataset."
                    )

                else:

                    st.success(
                        f"Best Model: "
                        f"**{best_model_name}**"
                    )


                    st.subheader(
                        "Model Comparison"
                    )


                    st.dataframe(
                        results,
                        use_container_width=True
                    )


                    # Save model
                    joblib.dump(
                        best_model,
                        "best_model.pkl"
                    )


                    st.success(
                        "Best model saved successfully."
                    )


                    # Prediction section
                    st.subheader(
                        "🔮 Prediction"
                    )


                    prediction_file = st.file_uploader(
                        "Upload new data for prediction",
                        type=["csv"],
                        key="prediction"
                    )


                    if prediction_file:

                        new_data = pd.read_csv(
                            prediction_file
                        )


                        predictions = (
                            best_model.predict(
                                new_data
                            )
                        )


                        prediction_df = pd.DataFrame({
                            "Prediction": predictions
                        })


                        st.dataframe(
                            prediction_df,
                            use_container_width=True
                        )


                        prediction_csv = (
                            prediction_df
                            .to_csv(index=False)
                            .encode("utf-8")
                        )


                        st.download_button(
                            "⬇️ Download Predictions",
                            prediction_csv,
                            "predictions.csv",
                            "text/csv"
                        )


    except Exception as e:

        st.error(
            f"Unable to process dataset: {e}"
        )