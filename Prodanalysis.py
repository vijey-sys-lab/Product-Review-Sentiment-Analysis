# PRODUCT REVIEW SENTIMENT ANALYSIS
# Developed by Vijey Prasanna

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report

# Create dataset
data = {
    "Review": [
        "This product is amazing",
        "I love this product",
        "Excellent quality and performance",
        "Very happy with my purchase",
        "Highly recommended",
        "Best product ever",
        "Works perfectly",
        "Great value for money",
        "Very useful product",
        "Amazing experience",

        "Worst product ever",
        "Very poor quality",
        "I hate this product",
        "Not worth the money",
        "Very disappointed",
        "Terrible experience",
        "Product stopped working",
        "Waste of money",
        "Bad quality",
        "I will never buy this again"
    ],

    "Sentiment": [
        "Positive", "Positive", "Positive", "Positive",
        "Positive", "Positive", "Positive", "Positive",
        "Positive", "Positive",

        "Negative", "Negative", "Negative", "Negative",
        "Negative", "Negative", "Negative", "Negative",
        "Negative", "Negative"
    ]
}

df = pd.DataFrame(data)

print("Dataset Loaded Successfully")
print(df.head())

# Clean data
df = df.dropna()
df["Review"] = df["Review"].str.lower()
df["Review"] = df["Review"].str.strip()

# Convert text into numerical features
vectorizer = TfidfVectorizer()

X = vectorizer.fit_transform(df["Review"])
y = df["Sentiment"]

# Split training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Train machine learning model
model = LogisticRegression()

model.fit(X_train, y_train)

print("\nModel Training Completed!")

# Predict test data
y_pred = model.predict(X_test)

# Evaluate model
accuracy = accuracy_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred, pos_label="Positive")

print("\nMODEL EVALUATION")
print("Accuracy:", round(accuracy * 100, 2), "%")
print("F1 Score:", round(f1, 2))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Predict new reviews
print("\nTEST YOUR OWN REVIEWS")

new_reviews = [
    "This product is fantastic",
    "Very bad product and poor quality",
    "I am happy with this purchase",
    "Complete waste of money"
]

new_data = vectorizer.transform(new_reviews)

predictions = model.predict(new_data)

for review, sentiment in zip(new_reviews, predictions):
    print("\nReview:", review)
    print("Sentiment:", sentiment)

print("\nSentiment Analysis Completed Successfully!")
