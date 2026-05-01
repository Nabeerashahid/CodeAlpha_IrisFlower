import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Load dataset
iris = pd.read_csv("Iris.csv")

# Show first rows
print(iris.head())

# Features and target
X = iris.drop(['Id', 'Species'], axis=1)
y = iris['Species']

# Convert labels into numbers
encoder = LabelEncoder()
y = encoder.fit_transform(y)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Create model
model = DecisionTreeClassifier()

# Train model
model.fit(X_train, y_train)

# Make predictions
predictions = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, predictions)
print("\nAccuracy:", accuracy)

# Classification Report
print("\nClassification Report:\n")
print(classification_report(y_test, predictions))

# Confusion Matrix
print("\nConfusion Matrix:\n")
print(confusion_matrix(y_test, predictions))