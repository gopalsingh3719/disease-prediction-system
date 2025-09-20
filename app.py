import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import pickle

# Page title
st.set_page_config(page_title='HealthGuard: Disease Prediction System', layout='wide')
st.title('🩺 HealthGuard: Disease Prediction System')

# Navigation
page = st.sidebar.selectbox('Select Prediction', ['Heart Disease', 'Diabetes', 'Parkinsons'])

# Load models function
def load_model(model_path):
    try:
        with open(model_path, 'rb') as f:
            return pickle.load(f)
    except:
        return None

# Helper function to prepare input features
def prepare_input_features(input_dict, expected_features):
    """
    Ensure input features match what the model expects
    """
    input_df = pd.DataFrame([input_dict])
    
    # Add missing features with default values (0)
    for feature in expected_features:
        if feature not in input_df.columns:
            input_df[feature] = 0
    
    # Ensure correct order of features
    input_df = input_df[expected_features]
    
    return input_df

# Heart Disease Prediction Page
if page == 'Heart Disease':
    st.header('❤️ Heart Disease Prediction')
    
    # Load heart disease model
    heart_model = load_model('heart_disease_model.sav')
    
    if heart_model is None:
        st.warning("Heart disease model not found. Please train the model first.")
        
        # Sample training code (you can remove this if you have your trained model)
        if st.button('Train Sample Heart Model'):
            # Create sample data for demonstration
            np.random.seed(42)
            n_samples = 1000
            sample_data = {
                'age': np.random.randint(30, 80, n_samples),
                'blood_pressure': np.random.randint(90, 200, n_samples),
                'cholesterol': np.random.randint(150, 350, n_samples),
                'max_heart_rate': np.random.randint(100, 200, n_samples),
                'oldpeak': np.random.uniform(0, 6, n_samples),
                'chest_pain': np.random.randint(0, 4, n_samples),
                'exercise_angina': np.random.randint(0, 2, n_samples),
                'target': np.random.randint(0, 2, n_samples)
            }
            
            df = pd.DataFrame(sample_data)
            X = df.drop('target', axis=1)
            y = df['target']
            
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
            
            heart_model = RandomForestClassifier(random_state=42)
            heart_model.fit(X_train, y_train)
            
            # Save the model
            with open('heart_disease_model.sav', 'wb') as f:
                pickle.dump(heart_model, f)
            
            st.success("Sample model trained and saved!")
            st.info("Please refresh the page to use the trained model.")
    
    else:
        # Input fields for heart disease prediction
        col1, col2, col3 = st.columns(3)
        
        with col1:
            age = st.slider('Age', 30, 100, 50)
            blood_pressure = st.slider('Blood Pressure', 90, 200, 120)
            cholesterol = st.slider('Cholesterol', 150, 350, 200)
            
        with col2:
            max_heart_rate = st.slider('Max Heart Rate', 100, 200, 150)
            oldpeak = st.slider('ST Depression (Oldpeak)', 0.0, 6.0, 1.0)
            
        with col3:
            chest_pain = st.selectbox('Chest Pain Type', ['Typical Angina', 'Atypical Angina', 'Non-anginal Pain', 'Asymptomatic'])
            exercise_angina = st.selectbox('Exercise Induced Angina', ['No', 'Yes'])
        
        # Convert categorical inputs to numerical
        chest_pain_map = {'Typical Angina': 0, 'Atypical Angina': 1, 'Non-anginal Pain': 2, 'Asymptomatic': 3}
        exercise_angina_map = {'No': 0, 'Yes': 1}
        
        chest_pain_num = chest_pain_map[chest_pain]
        exercise_angina_num = exercise_angina_map[exercise_angina]
        
        # Prepare input data
        input_data = {
            'age': age,
            'blood_pressure': blood_pressure,
            'cholesterol': cholesterol,
            'max_heart_rate': max_heart_rate,
            'oldpeak': oldpeak,
            'chest_pain': chest_pain_num,
            'exercise_angina': exercise_angina_num
        }
        
        # Predict button
        if st.button('Predict Heart Disease'):
            try:
                # Get the features the model expects
                expected_features = heart_model.feature_names_in_
                
                # Prepare input features
                input_df = prepare_input_features(input_data, expected_features)
                
                # Make prediction
                prediction = heart_model.predict(input_df)
                prediction_proba = heart_model.predict_proba(input_df)
                
                # Display results
                if prediction[0] == 1:
                    st.error(f'🫀 High risk of heart disease ({prediction_proba[0][1]*100:.2f}% probability)')
                    st.info('💡 Recommendation: Consult a cardiologist immediately.')
                else:
                    st.success(f'✅ Low risk of heart disease ({prediction_proba[0][0]*100:.2f}% probability)')
                    st.info('💡 Recommendation: Maintain a healthy lifestyle with regular exercise.')
                
            except Exception as e:
                st.error(f"Prediction error: {str(e)}")
                st.info("Please check that your model was trained with the correct features.")

# Diabetes Prediction Page
elif page == 'Diabetes':
    st.header('🩸 Diabetes Prediction')
    
    # Load diabetes model
    diabetes_model = load_model('diabetes_model.sav')
    
    if diabetes_model is None:
        st.warning("Diabetes model not found. Training a sample model...")
        
        # Create sample diabetes data
        np.random.seed(42)
        n_samples = 1000
        sample_data = {
            'Pregnancies': np.random.randint(0, 15, n_samples),
            'Glucose': np.random.randint(50, 200, n_samples),
            'BloodPressure': np.random.randint(60, 120, n_samples),
            'SkinThickness': np.random.randint(10, 50, n_samples),
            'Insulin': np.random.randint(0, 200, n_samples),
            'BMI': np.random.uniform(18, 40, n_samples),
            'DiabetesPedigreeFunction': np.random.uniform(0.1, 2.5, n_samples),
            'Age': np.random.randint(20, 80, n_samples),
            'Outcome': np.random.randint(0, 2, n_samples)
        }
        
        df = pd.DataFrame(sample_data)
        X = df.drop('Outcome', axis=1)
        y = df['Outcome']
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        diabetes_model = RandomForestClassifier(random_state=42)
        diabetes_model.fit(X_train, y_train)
        
        # Save the model
        with open('diabetes_model.sav', 'wb') as f:
            pickle.dump(diabetes_model, f)
        
        st.success("Sample diabetes model trained and saved!")
        st.info("Please refresh the page to use the trained model.")
    
    else:
        col1, col2, col3 = st.columns(3)
        
        with col1:
            pregnancies = st.slider('Pregnancies', 0, 15, 0)
            glucose = st.slider('Glucose', 50, 200, 100)
            blood_pressure = st.slider('Blood Pressure', 60, 120, 70)
            
        with col2:
            skin_thickness = st.slider('Skin Thickness', 10, 50, 20)
            insulin = st.slider('Insulin', 0, 200, 80)
            bmi = st.slider('BMI', 18.0, 40.0, 25.0)
            
        with col3:
            diabetes_pedigree = st.slider('Diabetes Pedigree', 0.1, 2.5, 0.5)
            age = st.slider('Age', 20, 80, 30)
        
        if st.button('Predict Diabetes'):
            try:
                # Prepare input data
                input_data = {
                    'Pregnancies': pregnancies,
                    'Glucose': glucose,
                    'BloodPressure': blood_pressure,
                    'SkinThickness': skin_thickness,
                    'Insulin': insulin,
                    'BMI': bmi,
                    'DiabetesPedigreeFunction': diabetes_pedigree,
                    'Age': age
                }
                
                # Get expected features
                expected_features = diabetes_model.feature_names_in_
                input_df = prepare_input_features(input_data, expected_features)
                
                # Make prediction
                prediction = diabetes_model.predict(input_df)
                prediction_proba = diabetes_model.predict_proba(input_df)
                
                if prediction[0] == 1:
                    st.error(f'🩸 High risk of diabetes ({prediction_proba[0][1]*100:.2f}% probability)')
                    st.info('💡 Recommendation: Monitor blood sugar levels and consult a doctor.')
                else:
                    st.success(f'✅ Low risk of diabetes ({prediction_proba[0][0]*100:.2f}% probability)')
                    st.info('💡 Recommendation: Maintain a balanced diet and regular exercise.')
                    
            except Exception as e:
                st.error(f"Prediction error: {str(e)}")

# Parkinsons Prediction Page
elif page == 'Parkinsons':
    st.header('🧠 Parkinsons Disease Prediction')
    
    # Load Parkinsons model
    parkinsons_model = load_model('parkinsons_model.sav')
    
    if parkinsons_model is None:
        st.warning("Parkinsons model not found. Training a sample model...")
        
        # Create sample parkinsons data
        np.random.seed(42)
        n_samples = 500
        sample_data = {
            'MDVP:Fo(Hz)': np.random.uniform(80, 260, n_samples),
            'MDVP:Fhi(Hz)': np.random.uniform(100, 600, n_samples),
            'MDVP:Flo(Hz)': np.random.uniform(60, 250, n_samples),
            'MDVP:Jitter(%)': np.random.uniform(0.001, 0.1, n_samples),
            'MDVP:Shimmer': np.random.uniform(0.001, 0.2, n_samples),
            'status': np.random.randint(0, 2, n_samples)
        }
        
        df = pd.DataFrame(sample_data)
        X = df.drop('status', axis=1)
        y = df['status']
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        parkinsons_model = RandomForestClassifier(random_state=42)
        parkinsons_model.fit(X_train, y_train)
        
        # Save the model
        with open('parkinsons_model.sav', 'wb') as f:
            pickle.dump(parkinsons_model, f)
        
        st.success("Sample Parkinsons model trained and saved!")
        st.info("Please refresh the page to use the trained model.")
    
    else:
        st.info("Enter voice measurement parameters for prediction:")
        
        col1, col2 = st.columns(2)
        
        with col1:
            mdvp_fo = st.slider('MDVP:Fo(Hz) - Average vocal frequency', 80.0, 260.0, 150.0)
            mdvp_fhi = st.slider('MDVP:Fhi(Hz) - Maximum vocal frequency', 100.0, 600.0, 200.0)
            mdvp_flo = st.slider('MDVP:Flo(Hz) - Minimum vocal frequency', 60.0, 250.0, 120.0)
            
        with col2:
            jitter = st.slider('Jitter(%) - Variation in frequency', 0.0, 0.1, 0.005)
            shimmer = st.slider('Shimmer - Variation in amplitude', 0.0, 0.2, 0.02)
        
        if st.button('Predict Parkinsons'):
            try:
                # Sample input data
                input_data = {
                    'MDVP:Fo(Hz)': mdvp_fo,
                    'MDVP:Fhi(Hz)': mdvp_fhi,
                    'MDVP:Flo(Hz)': mdvp_flo,
                    'MDVP:Jitter(%)': jitter,
                    'MDVP:Shimmer': shimmer
                }
                
                expected_features = parkinsons_model.feature_names_in_
                input_df = prepare_input_features(input_data, expected_features)
                
                prediction = parkinsons_model.predict(input_df)
                prediction_proba = parkinsons_model.predict_proba(input_df)
                
                if prediction[0] == 1:
                    st.error(f'🧠 Possible Parkinsons detected ({prediction_proba[0][1]*100:.2f}% probability)')
                    st.info('💡 Recommendation: Consult a neurologist for further evaluation.')
                else:
                    st.success(f'✅ No signs of Parkinsons ({prediction_proba[0][0]*100:.2f}% probability)')
                    st.info('💡 Recommendation: Regular check-ups are always recommended.')
                    
            except Exception as e:
                st.error(f"Prediction error: {str(e)}")

# Footer
st.markdown("---")
st.caption("⚠️ This is a demonstration tool. Always consult healthcare professionals for medical diagnoses.")