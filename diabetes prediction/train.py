import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import pickle as pkl

data = pd.read_csv('diabetes.csv')
df = pd.DataFrame(data)

x = df.drop(columns = 'Outcome', axis = 1)
y = df['Outcome']

scaler = StandardScaler()
x = scaler.fit_transform(x)

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size = 0.2, random_state = 42)

model = LogisticRegression()
model = model.fit(x_train, y_train)

pkl.dump(model, open('model.pkl', 'wb'))
pkl.dump(scaler, open('scaler.pkl', 'wb'))

print("Model Scaler saved successfully")




