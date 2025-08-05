import pickle as pkl
import pandas as pd
from sklearn.preprocessing import StandardScaler

scaler = pkl.load(open('scaler.pkl','rb'))
model = pkl.load(open('model.pkl','rb'))

new_data = pd.DataFrame({
    'Pregnancies': [5],
    'Glucose': [345],
    'BloodPressure': [234],
    'SkinThickness': [43],
    'Insulin': [42],
    'BMI': [325],
    'DiabetesPedigreeFunction': [768],
    'Age': [45]})

new_data = scaler.transform(new_data)

pred = model.predict(new_data)
print(pred)