# train_salary_model.py

import pandas as pd
from sklearn.linear_model import LinearRegression
import joblib

# Dataset
data = pd.DataFrame({
    'Experience': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    'Salary': [30000, 35000, 40000, 45000, 50000, 55000, 60000, 65000, 70000, 75000]
})

# Split data
X = data[['Experience']]
y = data['Salary']

# Train model
model = LinearRegression()
model.fit(X, y)

# Save model
joblib.dump(model, 'salary_model.pkl')
print("Model saved as salary_model.pkl")
