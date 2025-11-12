import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.metrics import accuracy_score


df = pd.read_csv('income.csv')
# input and output variables for regression
X = df[['age', 'education-num' ,'fnlwgt', 'capital-loss']]
Y = df[ 'hours-per-week']

# training sets and making it into a model
X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2, random_state=42)
model = LinearRegression()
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
r2 = r2_score(y_test, y_pred)
print(f"R-squared score: {r2}")

 