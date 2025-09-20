@echo off
cd /d "C:\Users\gopal\OneDrive\Desktop\disease-prediction-system"
call venv\Scripts\activate.bat
pip install streamlit pandas numpy scikit-learn
streamlit run app.py
pause