# ==========================
# Iris Flower Classification
# CodeAlpha Task 1
# ==========================

# Import required libraries
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# -----------------------------
# Load the dataset
# -----------------------------
df = pd.read_csv("Iris.csv")

print("First 5 Rows:")
print(df.head())

# -----------------------------
# Dataset Information
# -----------------------------
print("\nDataset Information:")
print(df.info())

# -----------------------------
# Statistical Summary
# -----------------------------
print("\nStatistical Summary:")
print(df.describe())

# -----------------------------
# Check Missing Values
# -----------------------------
print("\nMissing Values:")
print(df.isnull().sum())

# -----------------------------
# Drop the Id column
# -----------------------------
df = df.drop("Id", axis=1)

# -----------------------------
# Convert Species into Numbers
# -----------------------------
label_encoder = LabelEncoder()
df["Species"] = label_encoder.fit_transform(df["Species"])

print("\nEncoded Dataset:")
print(df.head())

# -----------------------------
# Separate Features and Target
# -----------------------------
X = df.drop("Species", axis=1)
y = df["Species"]

# -----------------------------
# Split the Dataset
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)

# -----------------------------
# Train the Model
# -----------------------------
model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)

print("\nModel trained successfully!")

# -----------------------------
# Make Predictions
# -----------------------------
y_pred = model.predict(X_test)

print("\nPredicted Values:")
print(y_pred)

print("\nActual Values:")
print(y_test.values)

# -----------------------------
# Model Accuracy
# -----------------------------
accuracy = accuracy_score(y_test, y_pred)

print(f"\nModel Accuracy: {accuracy * 100:.2f}%")

# -----------------------------
# Confusion Matrix
# -----------------------------
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# -----------------------------
# Classification Report
# -----------------------------
print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=label_encoder.classes_
))

# -----------------------------
# Feature Importance
# -----------------------------
importance = pd.Series(
    model.feature_importances_,
    index=X.columns
)

plt.figure(figsize=(8,5))
importance.sort_values().plot(kind="barh")
plt.title("Feature Importance")
plt.xlabel("Importance Score")
plt.ylabel("Features")
plt.tight_layout()
plt.show()
