# ============================================
# CodeAlpha Task 4 - Sales Prediction using Python
# ============================================

# Import required libraries
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# --------------------------------------------
# Load the dataset
# --------------------------------------------
df = pd.read_csv("Advertising.csv")

print("First 5 Rows:")
print(df.head())

# --------------------------------------------
# Dataset Information
# --------------------------------------------
print("\nDataset Information:")
print(df.info())

# --------------------------------------------
# Statistical Summary
# --------------------------------------------
print("\nStatistical Summary:")
print(df.describe())

# --------------------------------------------
# Check Missing Values
# --------------------------------------------
print("\nMissing Values:")
print(df.isnull().sum())

# --------------------------------------------
# Remove unnecessary column (if present)
# --------------------------------------------
if "Unnamed: 0" in df.columns:
    df.drop("Unnamed: 0", axis=1, inplace=True)

print("\nDataset after removing unnecessary columns:")
print(df.head())

# --------------------------------------------
# Select Features and Target
# --------------------------------------------
X = df[["TV", "Radio", "Newspaper"]]
y = df["Sales"]

# --------------------------------------------
# Split the dataset
# --------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)

# --------------------------------------------
# Train the Linear Regression Model
# --------------------------------------------
model = LinearRegression()

model.fit(X_train, y_train)

print("\nModel Trained Successfully!")

# --------------------------------------------
# Make Predictions
# --------------------------------------------
y_pred = model.predict(X_test)

print("\nPredicted Sales:")
print(y_pred)

print("\nActual Sales:")
print(y_test.values)

# --------------------------------------------
# Model Evaluation
# --------------------------------------------
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nModel Performance")
print("----------------------------")
print(f"Mean Absolute Error (MAE): {mae:.2f}")
print(f"Mean Squared Error (MSE): {mse:.2f}")
print(f"R² Score: {r2:.2f}")

# --------------------------------------------
# Actual vs Predicted Sales Graph
# --------------------------------------------
plt.figure(figsize=(8,6))
plt.scatter(y_test, y_pred)
plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")
plt.title("Actual vs Predicted Sales")
plt.grid(True)
plt.show()

# --------------------------------------------
# Advertising Impact
# --------------------------------------------
coefficients = pd.DataFrame({
    "Advertising Platform": X.columns,
    "Coefficient": model.coef_
})

print("\nAdvertising Impact:")
print(coefficients)

# --------------------------------------------
# Bar Chart - Advertising Impact
# --------------------------------------------
plt.figure(figsize=(8,6))

plt.scatter(
    y_test,
    y_pred,
    marker='x',      # Cross markers
    s=80             # Marker size
)

plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")
plt.title("Actual vs Predicted Sales")
plt.grid(True)

plt.show()

# --------------------------------------------
# Predict Sales for New Advertisement Budget
# --------------------------------------------
new_data = pd.DataFrame({
    "TV": [150],
    "Radio": [25],
    "Newspaper": [20]
})

predicted_sales = model.predict(new_data)

print("\nPredicted Sales for:")
print(new_data)

print(f"\nEstimated Sales: {predicted_sales[0]:.2f}")