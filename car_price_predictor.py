# -*- coding: utf-8 -*-
"""Car Price Predictor - Corrected Code"""

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn import metrics
import datetime

# --- 1. Load and Inspect Data ---
try:
    df = pd.read_csv('cardata.csv')
    print("Dataset loaded successfully.")
except FileNotFoundError:
    print("Error: 'cardata.csv' not found. Please make sure the dataset file is in the correct folder.")
    exit()

print("\n--- Initial Data Info ---")
df.info()
print("\n--- First 5 Rows of Data ---")
print(df.head())
print("\n--- Statistical Summary ---")
print(df.describe())
print("\n--- Checking for Missing Values ---")
print(df.isnull().sum())

# --- 2. Data Preprocessing & Feature Engineering ---
df_processed = df.drop(columns=['Car_Name'])
current_year = datetime.datetime.now().year
df_processed['Age'] = current_year - df_processed['Year']
df_processed = df_processed.drop(columns=['Year'])
df_processed = pd.get_dummies(df_processed, columns=['Fuel_Type', 'Seller_Type', 'Transmission'], drop_first=True)

print("\n--- Data After Preprocessing and Feature Engineering ---")
print(df_processed.head())

# --- 3. Exploratory Data Analysis (EDA) ---
plt.figure(figsize=(12, 8))
sns.heatmap(df_processed.corr(), annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Correlation Matrix of All Features')
plt.tight_layout()
plt.savefig('correlation_heatmap.png')
plt.close()

# --- 4. Model Training ---
X = df_processed.drop(columns=['Selling_Price'])
y = df_processed['Selling_Price']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LinearRegression()
model.fit(X_train, y_train)
print(f"\nModel training completed successfully!")

# --- 5. Model Evaluation ---
y_pred = model.predict(X_test)
mae = metrics.mean_absolute_error(y_test, y_pred)
mse = metrics.mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = metrics.r2_score(y_test, y_pred)

print("\n--- Model Evaluation Metrics ---")
print(f"R-squared (R2) Score:      {r2:.2f}")
print(f"Mean Absolute Error (MAE):   {mae:.2f}")
print(f"Mean Squared Error (MSE):    {mse:.2f}")
print(f"Root Mean Squared Error (RMSE): {rmse:.2f}")

# --- 6. Visualization of Results ---
plt.figure(figsize=(10, 6))
sns.regplot(x=y_test, y=y_pred, scatter_kws={'alpha':0.6}, line_kws={'color':'red', 'ls':'--'})
plt.xlabel('Actual Price (in Lakhs)')
plt.ylabel('Predicted Price (in Lakhs)')
plt.title('Actual vs. Predicted Car Prices')
plt.grid(True)
plt.tight_layout()
plt.savefig('actual_vs_predicted.png')
plt.close()

print("\nSuccessfully generated 'correlation_heatmap.png' and 'actual_vs_predicted.png'.")
print("Project script finished.")

# --- 7. Test with a Single Prediction ---
print("\n---------------------------------")
print("--- Testing with a single car ---")
print("---------------------------------")

new_car_details = {
    'Present_Price': 5.5,
    'Kms_Driven': 35000,
    'Owner': 0,
    'Year': 2016,
    'Fuel_Type': 'Petrol',
    'Seller_Type': 'Individual',
    'Transmission': 'Manual'
}

test_car_df = pd.DataFrame([new_car_details])
test_car_df['Age'] = current_year - test_car_df['Year']
test_car_df = test_car_df.drop(columns=['Year'])
test_car_df = pd.get_dummies(test_car_df, columns=['Fuel_Type', 'Seller_Type', 'Transmission'], drop_first=True)
model_columns = X_train.columns
test_car_df = test_car_df.reindex(columns=model_columns, fill_value=0)

final_prediction = model.predict(test_car_df)

print(f"\nDetails of the car to be predicted: \n{new_car_details}")
print("\n---------------------------------")
print(f"Predicted Selling Price: {final_prediction[0]:.2f} Lakhs")
print("---------------------------------")
