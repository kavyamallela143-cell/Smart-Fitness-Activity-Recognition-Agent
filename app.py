import streamlit as st
import joblib

# Load saved files
model = joblib.load("fitness_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")
encoder = joblib.load("label_encoder.pkl")

st.set_page_config(
    page_title="Smart Fitness Activity Recognition Agent",
    page_icon="🏋️",
    layout="centered"
)

st.title("🏋️ Smart Fitness Activity Recognition Agent")

st.write("Predict the Exercise Type using Machine Learning")

st.markdown("---")

title = st.text_input("Exercise Title")

description = st.text_area("Exercise Description")

bodypart = st.text_input("Body Part")

equipment = st.text_input("Equipment")

level = st.selectbox(
    "Difficulty Level",
    ["Beginner", "Intermediate", "Expert"]
)

if st.button("Predict Exercise Type"):

    text = (
        title + " " +
        description + " " +
        bodypart + " " +
        equipment + " " +
        level
    )

    vector = vectorizer.transform([text])

    prediction = model.predict(vector)

    result = encoder.inverse_transform(prediction)[0]

    st.success(f"Predicted Exercise Type : **{result}**")