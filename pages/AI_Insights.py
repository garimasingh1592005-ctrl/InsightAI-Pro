import os
import time
import streamlit as st
from google import genai

st.set_page_config(
    page_title="AI Insights",
    page_icon="🧠",
    layout="wide"
)

st.title("🧠 AI Business Insights")

# ----------------------------
# Load Dataset
# ----------------------------
df = st.session_state.get("df")

if df is None:
    st.warning("📂 No dataset loaded.")
    st.info("Please upload a dataset from the Dashboard first.")
    st.stop()

st.success("✅ Dataset Loaded")

st.subheader("Dataset Preview")
st.dataframe(df.head())

# ----------------------------
# Get Gemini API Key
# ----------------------------
api_key = os.getenv("GOOGLE_API_KEY") or st.session_state.get("gemini_api_key", "")

st.divider()

if not api_key:
    st.warning("⚠️ Gemini API Key not found.")
    st.info("Create one at: https://aistudio.google.com/app/apikey")

    api_key = st.text_input(
        "Enter Gemini API Key",
        type="password"
    )

    if st.button("Save API Key"):
        if api_key:
            st.session_state["gemini_api_key"] = api_key
            st.success("✅ API Key Saved!")
            st.rerun()
        else:
            st.error("Please enter a valid API Key.")

    st.stop()

st.success("✅ Gemini API Key Loaded!")

# ----------------------------
# Generate AI Insights
# ----------------------------
if st.button("Generate AI Insights"):

    try:
        client = genai.Client(api_key=api_key)

        prompt = f"""
You are an expert Business Data Analyst.

Analyze the following dataset.

Dataset Shape:
{df.shape}

Columns:
{list(df.columns)}

First 20 Rows:
{df.head(20).to_string(index=False)}

Summary Statistics:
{df.describe(include='all').to_string()}

Provide:

1. Executive Summary
2. Key Business Insights
3. Trends
4. Anomalies
5. Recommendations
6. Business Opportunities
"""

        with st.spinner("🤖 Gemini is analyzing your dataset..."):

            response = None

            for attempt in range(3):
                try:
                    response = client.models.generate_content(
                        model="models/gemini-flash-latest",
                        contents=prompt
                    )
                    break
                except Exception as e:
                    if "503" in str(e):
                        time.sleep(5)
                    else:
                        raise e

        if response:
            st.success("✅ Analysis Complete!")
            st.subheader("📊 AI Insights")
            st.markdown(response.text)
        else:
            st.error("❌ Gemini is currently busy. Please try again in a few minutes.")

    except Exception as e:
        st.error(f"❌ Error: {e}")