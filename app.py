import streamlit as st
import pandas as pd
import pickle
import os

# Get the folder where app.py lives
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Build absolute paths to your model files (one level up to reach /model)
model_filename = os.path.join(BASE_DIR, '..', '..', 'model', 'model.pkl')
mean_std_path = os.path.join(BASE_DIR, '..', '..', 'model', 'mean_std_values.pkl')

# Debug: show paths being used
st.write("Model path:", model_filename)
st.write("Mean/Std path:", mean_std_path)

# Make sure the files exist
if not os.path.exists(model_filename):
    st.error(f"Model file not found: {model_filename}")
    st.stop()
if not os.path.exists(mean_std_path):
    st.error(f"Mean/Std file not found: {mean_std_path}")
    st.stop()

# Load the model and mean/std values
with open(model_filename, 'rb') as file:
    model = pickle.load(file)

with open(mean_std_path, 'rb') as f:
    mean_std_values = pickle.load(f)

def main():
    st.title('Heart Disease Prediction')

    age = st.slider('Age', 18, 100, 50)

    sex_options = ['Male', 'Female']
    sex = st.selectbox('Sex', sex_options)
    sex_num = 1 if sex == 'Male' else 0

    cp_options = ['Typical Angina', 'Atypical Angina', 'Non-anginal Pain', 'Asymptomatic']
    cp = st.selectbox('Chest Pain Type', cp_options)
    cp_num = cp_options.index(cp)

    trestbps = st.slider('Resting Blood Pressure', 90, 200, 120)
    chol = st.slider('Cholesterol', 100, 600, 250)

    fbs_options = ['False', 'True']
    fbs = st.selectbox('Fasting Blood Sugar > 120 mg/dl', fbs_options)
    fbs_num = fbs_options.index(fbs)

    restecg_options = ['Normal', 'ST-T Abnormality', 'Left Ventricular Hypertrophy']
    restecg = st.selectbox('Resting Electrocardiographic Results', restecg_options)
    restecg_num = restecg_options.index(restecg)

    thalach = st.slider('Maximum Heart Rate Achieved', 70, 220, 150)

    exang_options = ['No', 'Yes']
    exang = st.selectbox('Exercise Induced Angina', exang_options)
    exang_num = exang_options.index(exang)

    oldpeak = st.slider('ST Depression Induced by Exercise Relative to Rest', 0.0, 6.2, 1.0)

    slope_options = ['Upsloping', 'Flat', 'Downsloping']
    slope = st.selectbox('Slope of the Peak Exercise ST Segment', slope_options)
    slope_num = slope_options.index(slope)

    ca = st.slider('Number of Major Vessels Colored by Fluoroscopy', 0, 4, 1)

    thal_options = ['Normal', 'Fixed Defect', 'Reversible Defect']
    thal = st.selectbox('Thalassemia', thal_options)
    thal_num = thal_options.index(thal)

    if st.button('Predict'):
        user_input = pd.DataFrame(data={
            'age': [age],
            'sex': [sex_num],
            'cp': [cp_num],
            'trestbps': [trestbps],
            'chol': [chol],
            'fbs': [fbs_num],
            'restecg': [restecg_num],
            'thalach': [thalach],
            'exang': [exang_num],
            'oldpeak': [oldpeak],
            'slope': [slope_num],
            'ca': [ca],
            'thal': [thal_num]
        })

        # Standardize input
        user_input = (user_input - mean_std_values['mean']) / mean_std_values['std']

        prediction = model.predict(user_input)
        prediction_proba = model.predict_proba(user_input)

        if prediction[0] == 1:
            bg_color = 'red'
            prediction_result = 'Positive'
        else:
            bg_color = 'green'
            prediction_result = 'Negative'

        confidence = prediction_proba[0][1] if prediction[0] == 1 else prediction_proba[0][0]

        st.markdown(
            f"<p style='background-color:{bg_color}; color:white; padding:10px;'>"
            f"Prediction: {prediction_result}<br>"
            f"Confidence: {((confidence*10000)//1)/100}%</p>",
            unsafe_allow_html=True
        )

if __name__ == '__main__':
    main()