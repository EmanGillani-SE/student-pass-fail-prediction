import streamlit as st
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

st.title("Student Pass/Fail Prediction")

data = {
    'study_hours': [1, 2, 3, 4, 5, 6, 7, 8],
    'attendance': [30, 40, 50, 60, 70, 80, 90, 95],
    'marks': [20, 30, 40, 50, 60, 70, 80, 90],
    'result': ['Fail', 'Fail', 'Fail', 'Fail',
               'Pass', 'Pass', 'Pass', 'Pass']
}

df = pd.DataFrame(data)

X = df[['study_hours', 'attendance', 'marks']]
y = df['result']

model = DecisionTreeClassifier()
model.fit(X, y)

st.subheader("Enter Student Details")

hours = st.number_input("Study Hours", 0, 24)
attendance = st.number_input("Attendance (%)", 0, 100)
marks = st.number_input("Marks", 0, 100)

if st.button("Predict Result"):
    prediction = model.predict([[hours, attendance, marks]])

    if prediction[0] == "Pass":
        st.success("Student is Predicted to PASS!")
    else:
        st.error("Student is Predicted to FAIL!")
        