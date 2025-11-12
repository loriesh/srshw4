import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.metrics import accuracy_score

df = pd.read_csv('income.csv')

# input and output variables for regression
X = df[['age', 'fnlwgt', 'education-num', 'capital-gain', 'capital-loss', 'hours-per-week']]
Y = df['income']

X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2, random_state=42)
model = LogisticRegression()
model.fit(X_train, y_train)

#beta intercept and beta coefficients for x variable (how much input has on the output)
print(model.intercept_)
print(model.coef_)

# predicting the output variable
y_pred = model.predict(X_test)

# comparing results to predictions 
predictions = pd.DataFrame({'Actual': y_test, 'Predicted': y_pred})
print(predictions.head()) # head displays first few rows of the dataframe

# evaluating the model, the closer it is to one the more accurate our model is 
print("Accuracy:", accuracy_score(y_test, y_pred))