import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

st.markdown(
    """
<style>
.stApp {
    background-color:black ;}<style>""",
    unsafe_allow_html=True
)
# --- STEP 1: LOAD AND PREPARE DATA ---
df = pd.read_csv('wine.csv') # Make sure this file is in the same folder!

# SVM Logic: Quality > 5 is "Good"
y = df['quality'] > 5 
x = df.iloc[:, :-1] 

# Splitting and Scaling exactly like your project
x_train, x_test, y_train, y_test = train_test_split(x, y, random_state=0, test_size=0.25)
ss = StandardScaler()
scaled_x_train = ss.fit_transform(x_train)

# Train the SVM Classifier
svc_clf = SVC(kernel='rbf', gamma='auto')
svc_clf.fit(scaled_x_train, y_train)

# --- STEP 2: STREAMLIT INTERFACE ---
st.title("Wine Quality Predictor 🍷")
st.write("Adjust the sliders to see if the wine is a **Good wine** or a **Bad wine**!")

# Creating sliders for all 11 chemical factors
fixed_acidity = st.slider('Fixed Acidity', 4.0, 16.0, 8.0)
volatile_acidity = st.slider('Volatile Acidity', 0.1, 1.6, 0.5)
citric_acid = st.slider('Citric Acid', 0.0, 1.0, 0.3)
residual_sugar = st.slider('Residual Sugar', 0.9, 15.0, 2.5)
chlorides = st.slider('Chlorides', 0.01, 0.6, 0.05)
free_sulfur = st.slider('Free Sulfur Dioxide', 1.0, 72.0, 15.0)
total_sulfur = st.slider('Total Sulfur Dioxide', 6.0, 289.0, 46.0)
density = st.slider('Density', 0.990, 1.004, 0.99)
ph = st.slider('pH', 2.7, 4.0, 3.2)
sulphates = st.slider('Sulphates', 0.3, 2.0, 0.6)
alcohol = st.slider('Alcohol', 8.0, 15.0, 10.0)

# --- STEP 3: PREDICTION ---
if st.button('Predict Quality'):
    # Put sliders into a list
    user_input = np.array([[fixed_acidity, volatile_acidity, citric_acid, residual_sugar, 
                           chlorides, free_sulfur, total_sulfur, density, ph, sulphates, alcohol]])
    
    # Scale input and predict
    scaled_input = ss.transform(user_input)
    prediction = svc_clf.predict(scaled_input)
    
    if prediction[0] == True:
        st.success("Result: This is a GOOD wine!")
    else:
        st.error("Result: This is a BAD wine.")