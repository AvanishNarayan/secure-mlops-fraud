import streamlit as st
import requests
import pandas as pd
import io

st.title("Fraud Detection System")
st.write("Upload transaction CSV file to get fraud predictions.")

uploaded_file = st.file_uploader("Upload CSV", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file, header=None)
    st.write("Preview of uploaded file:", df.head())

    buffer = io.BytesIO()
    df.to_csv(buffer, index=False, header=False)
    buffer.seek(0)

    with st.spinner("Sending to backend API..."):
        response = requests.post(
            "http://127.0.0.1:5000/predict",
            files={"file": ("data.csv", buffer, "text/csv")}
        )

    if response.status_code != 200:
        st.error(f"Error: {response.json()}")
    else:
        results = response.json()["predictions"]
        st.write("Prediction Results:", pd.DataFrame(results))
