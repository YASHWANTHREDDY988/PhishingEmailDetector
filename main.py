from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

emails = [
    "Congratulations you won a prize click here",
    "Your bank account is suspended verify now",
    "Meeting at 10 AM tomorrow",
    "Project submission deadline extended"
]

labels = ["Phishing", "Phishing", "Safe", "Safe"]

vectorizer = CountVectorizer()
X = vectorizer.fit_transform(emails)

model = MultinomialNB()
model.fit(X, labels)

msg = input("Enter email text: ")

test = vectorizer.transform([msg])
prediction = model.predict(test)

print("Prediction:", prediction[0])