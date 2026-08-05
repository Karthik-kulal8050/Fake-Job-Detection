import streamlit as st

from src.predict import predict_job

st.title("Fake Job Posting Detection")

st.write(
    "Enter a job description to check whether it is Real or Fake."
)

job_description = st.text_area(
    "Enter Job Description"
)

if st.button("Predict"):

    if job_description.strip() == "":

        st.warning(
            "Please enter a job description."
        )

    else:

        prediction = predict_job(
            job_description
        )

        st.success(
            f"Prediction : {prediction}"
        )