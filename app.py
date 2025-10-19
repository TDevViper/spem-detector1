import streamlit as st
import joblib
from utils import transform_text

# Load model and vectorizer
model = joblib.load('spam_model.pkl')
cv = joblib.load('cv.pkl')

st.title("Arnav’s Spam Filter AI")
user_input = st.text_area("Enter your message:")

if st.button("Check"):
    transformed = transform_text(user_input)
    vect = cv.transform([transformed])
    result = model.predict(vect)[0]
    st.write("🚨 Spam!" if result == 'spam' else "✅ Not Spam (Ham)")
