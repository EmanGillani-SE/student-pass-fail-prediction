import pandas as pd
from sklearn.tree import DecisionTreeClassifier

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

hours = float(input("Enter study hours: "))
attendance = float(input("Enter attendance: "))
marks = float(input("Enter previous marks: "))

prediction = model.predict([[hours, attendance, marks]])

print("Student Result:", prediction[0])