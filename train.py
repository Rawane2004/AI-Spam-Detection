import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import  MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score

df = pd.read_csv("data/spam_dataset.csv")
print(df.head())

X= df["Message"]
Y= df["Label"]

X_train, X_test, Y_train, Y_test = train_test_split(
X,
Y,
test_size=0.2,
random_state=42
)


model= Pipeline([
   ("vectorizer", TfidfVectorizer()),
   ("classifier", MultinomialNB())
])

model.fit(X_train, Y_train)

joblib.dump(model, "models/spam_model.pkl")
print("Model Saved Successfully!")

predictions = model.predict(X_test)

probabilities= model.predict_proba(X_test)

accuracy = accuracy_score(Y_test, predictions)
print("Accuracy:", accuracy)

print("\n=== spam Detector ===")
user_message =input("Enter a message: ")
predictions=model.predict([user_message])
probabilities = model.predict_proba([user_message])
confidence= probabilities.max()*100
print ("\nPrediction", predictions[0])
print (f"Confidence: {confidence:.2f}%")