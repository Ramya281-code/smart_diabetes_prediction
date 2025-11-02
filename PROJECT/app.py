import streamlit as st
import pickle
import numpy as np

# Load your trained model
model = pickle.load(open('diabetes_model.pkl', 'rb'))

st.title("Diabetes Prediction System")

# Input widgets with unique keys
preg = st.number_input("Number of Pregnancies", min_value=0, key="preg")
glucose = st.number_input("Glucose Level", min_value=0, key="glucose")
bp = st.number_input("Blood Pressure", min_value=0, key="bp")
skin = st.number_input("Skin Thickness", min_value=0, key="skin")
insulin = st.number_input("Insulin Level", min_value=0, key="insulin")
bmi = st.number_input("BMI", min_value=0.0, key="bmi")
dpf = st.number_input("Diabetes Pedigree Function", min_value=0.0, key="dpf")
age = st.number_input("Age", min_value=0, key="age")

if st.button("Predict"):
    features = np.array([[preg, glucose, bp, skin, insulin, bmi, dpf, age]])
    prediction = model.predict(features)
    
    if prediction[0] == 1:
        st.error("The person is likely to have diabetes.")
        st.subheader("Health Recommendations")
        st.write("*Health Tips for Diabetes Control:*")
        st.write("- Eat more vegetables, whole grains, and low-sugar foods.")
        st.write("- Do at least 30 minutes of physical activity daily.")
        st.write("- Check your glucose levels regularly.")
        st.write("- Avoid sugary drinks and fried food.")
        st.write("- Consult your doctor for regular follow-ups.")
    else:
        st.success("The person is not likely to have diabetes.")
        st.subheader("Health Recommendations")
        st.write("*Health Tips for Maintaining Good Health:*")
        st.write("- Continue following a balanced diet.")
        st.write("- Exercise at least 3-4 times a week.")
        st.write("- Drink plenty of water and sleep well.")
        st.write("- Avoid excessive junk food and stress.")
        st.write("- Regular health checkups are recommended.")