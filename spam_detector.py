# Save this as spam_detector.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

# Your dataset - in real life this would be much bigger
messages = [
    "Win a free iPhone now!", 
    "Hey, are we still meeting tomorrow?",
    "Claim your prize money!!!",
    "Can you send me the report?",
    "You've won the lottery!",
    "Meeting at 3pm in conference room",
]

labels = [1, 0, 1, 0, 1, 0]  # 1 = spam, 0 = not spam

# Split into training (80%) and testing (20%)
X_train, X_test, y_train, y_test = train_test_split(
    messages, labels, test_size=0.2, random_state=42
)

print(f"Training samples: {len(X_train)}")
print(f"Testing samples: {len(X_test)}")

# Convert text to numbers (computers need numbers)
vectorizer = CountVectorizer()
X_train_counts = vectorizer.fit_transform(X_train)
X_test_counts = vectorizer.transform(X_test)

# Train the model
model = MultinomialNB()
model.fit(X_train_counts, y_train)

# Test the model
accuracy = model.score(X_test_counts, y_test)
print(f"Accuracy: {accuracy * 100:.1f}%")

# Try predicting a new message
new_message = ["Free money click here"]
new_message_counts = vectorizer.transform(new_message)
prediction = model.predict(new_message_counts)
print(f"Is '{new_message[0]}' spam? {'Yes' if prediction[0] == 1 else 'No'}")