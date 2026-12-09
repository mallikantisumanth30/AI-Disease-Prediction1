# =====================================
# AI-Based Disease Prediction System
# Developed by: SUMANTH MALLIKANTI
# =====================================

# Import Libraries
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

print("=" * 50)
print(" AI-Based Disease Prediction System ")
print("=" * 50)
# Load Dataset
print("\nLoading Dataset...")

df = pd.read_csv("disease_dataset.csv")

print("Dataset Loaded Successfully!\n")
print("First 5 Records of Dataset")
print(df.head())
print("\nDataset Information")
print(df.info())
print("\nDataset Shape")
print(df.shape)
print("\nMissing Values")
print(df.isnull().sum())
# =====================================
# Separate Features and Target
# =====================================

X = df.iloc[:, :-1]
y = df.iloc[:, -1]

print("\nFeatures (X):")
print(X.head())

print("\nTarget (Disease):")
print(y.head())
# =====================================
# Label Encoding
# =====================================

le = LabelEncoder()

y = le.fit_transform(y)

print("\nEncoded Disease Labels:")
print(y[:10])
# =====================================
# Train Test Split
# =====================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining Data Shape :", X_train.shape)
print("Testing Data Shape :", X_test.shape)
# =====================================
# Train Decision Tree Model
# =====================================

model = DecisionTreeClassifier(random_state=42)

model.fit(X_train, y_train)

print("\nModel Training Completed Successfully!")
# =====================================
# Model Prediction
# =====================================

prediction = model.predict(X_test)

print("\nPrediction Completed!")
# =====================================
# Accuracy
# =====================================

accuracy = accuracy_score(y_test, prediction)

print("\nModel Accuracy :", round(accuracy * 100, 2), "%")
# =====================================
# Confusion Matrix
# =====================================

print("\nConfusion Matrix\n")

print(confusion_matrix(y_test, prediction))
# =====================================
# User Input
# =====================================

# =====================================
# User Input
# =====================================

print("\nEnter Symptoms")
print("Enter 1 = Yes")
print("Enter 0 = No")

# Function to accept only 0 or 1
def get_input(symptom):
    while True:
        try:
            value = int(input(f"{symptom} (0=No, 1=Yes): "))
            if value in [0, 1]:
                return value
            else:
                print("❌ Invalid Input! Please enter only 0 or 1.")
        except ValueError:
            print("❌ Invalid Input! Please enter only numbers (0 or 1).")

# Get User Inputs
fever = get_input("Fever")
cough = get_input("Cough")
headache = get_input("Headache")
fatigue = get_input("Fatigue")
sore_throat = get_input("Sore Throat")

# Create Input Data
user_data = pd.DataFrame(
    [[fever, cough, headache, fatigue, sore_throat]],
    columns=X.columns
)

# Predict Disease
prediction = model.predict(user_data)

# Convert Predicted Label to Disease Name
disease = le.inverse_transform(prediction)

# Display Result
print("\n===================================")
print("Predicted Disease :", disease[0])
print("===================================")