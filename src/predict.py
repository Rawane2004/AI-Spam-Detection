import joblib
model=joblib.load("models/spam_model.pkl")
print("== AI spam detector==")

while True:
    message= input("\nEnter Message: ")
    if message.lower()=="exit": 
        break
    prediction= model.predict([message])
    probabilities= model.predict_proba([message])[0]
    confidence=max(probabilities)*100

    print(f"\nPrediction: {prediction[0]}")
    print(f"Confidence: {confidence:.2f}%")