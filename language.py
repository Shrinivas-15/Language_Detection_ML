import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# 1. Load data
df = pd.read_csv("/content/language.csv")

# 2. Split data
X = df["Text"]
y = df["Language"]

# 3. Convert text to numbers
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(X)

# 4. Train model
model = LogisticRegression()
model.fit(X, y)

# 5. Take input from user
while True:
    text = input("\nEnter text (or type 'exit'): ")

    if text == "exit":
        break

    data = vectorizer.transform([text])
    prediction = model.predict(data)

    print("Predicted Language:", prediction[0])