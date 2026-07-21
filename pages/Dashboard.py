import streamlit as st
import pandas as pd
from pathlib import Path

st.set_page_config(page_title="Dashboard", page_icon="📁", layout="wide")

st.title("📁 Data Dashboard")
st.write("Upload your dataset or use one of the built-in sample datasets.")

st.divider()

st.subheader("📂 Load Dataset")

col1, col2 = st.columns([2,1])

with col1:
    uploaded_file = st.file_uploader(
        "Upload CSV or Excel",
        type=["csv", "xlsx"]
    )

with col2:
    sample = st.selectbox(
        "Or choose sample dataset",
        [
            "None",
            "sales.csv",
            "marketing.csv",
            "employee_attrition.csv"
        ]
    )

df = None

if uploaded_file is not None:

    if uploaded_file.name.endswith(".csv"):
        df = pd.read_csv(uploaded_file)
    else:
        df = pd.read_excel(uploaded_file)

elif sample != "None":

    sample_path = Path("sample_data") / sample

    if sample_path.exists():
        df = pd.read_csv(sample_path)
    else:
        st.error(f"{sample} not found.")

if df is not None:

    st.session_state["df"] = df

    st.success("Dataset loaded successfully.")

    st.divider()

    rows, cols, miss, dup = st.columns(4)

    rows.metric("Rows", df.shape[0])
    cols.metric("Columns", df.shape[1])
    miss.metric("Missing", int(df.isnull().sum().sum()))
    dup.metric("Duplicates", int(df.duplicated().sum()))

    st.divider()

    st.subheader("Dataset Preview")

    st.dataframe(
        df,
        use_container_width=True,
        height=400
    )

    st.divider()

    st.subheader("Column Information")

    info = pd.DataFrame({
        "Column": df.columns,
        "Datatype": df.dtypes.astype(str),
        "Missing": df.isnull().sum().values,
        "Unique Values": df.nunique().values
    })

    st.dataframe(info, use_container_width=True)

    st.divider()

    st.subheader("Numerical Statistics")

    st.dataframe(
        df.describe(include="all").fillna(""),
        use_container_width=True
    )

else:

    st.info("Upload a dataset or choose one of the sample datasets.")