import streamlit as st
import pandas as pd

from modules.data_profiler import get_dataset_profile

st.set_page_config(
    page_title="AutoAnalyst",
    page_icon="📊",
    layout="wide"
)
st.title("📊 AutoAnalyst")
st.subheader("Automated Machine Learning & Data Analysis Platform")

st.write(
    "Upload a dataset and AutoAnalyst will automatically"
    "analyze its structure and data quality."
)

uploaded_file=st.file_uploader(
    "Upload your dataset",
    type=["csv","xlsx"]
)

if uploaded_file is not None:
    try:
        if uploaded_file.name.endswith(".csv"):
            df=pd.read_csv(uploaded_file)
        else:
            df=pd.read_excel(uploaded_file) 

        st.success("Dataset uploaded successfully!")

        profile=get_dataset_profile(df)

        #Dataset Overview
        st.header("📊Dataset Overview")

        col1, col2, col3, col4=st.columns(4)

        col1.metric("Rows", profile["rows"])
        col2.metric("Columns", profile["columns"])
        col3.metric("Missing Values", profile["missing_values"])
        col4.metric("Dupliate Rows", profile["duplicate_rows"])

        #Data preview
        st.header("🔍Data Preview")

        st.dataframe(
            df.head(10),
            use_container_width=True
        )

        #Column Information
        st.header("🧾Column Information")

        st.dataframe(
            profile["column_info"],
            use_container_width=True
        )

        #Data types
        st.header("📊Feature types")
        col1, col2=st.columns(2)
        with col1:
            st.subheader("Numerical Features")
            for column in profile["numerical_columns"]:
                st.write("•",column)

        with col2:
            st.subheader("Categorical Features")

            for column in profile["categorical_columns"]:
                st.write("•",column)

    except Exception as e:
        st.error(f"Unable to process the dataset: {e}")                    
