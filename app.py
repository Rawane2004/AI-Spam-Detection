from flask import Flask, render_template, request, jsonify
import joblib

app = Flask(__name__)

model = joblib.load("models/spam_model.pkl")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    data = request.get_json()

    message = data["message"]

    prediction = model.predict([message])[0]

    confidence = max(model.predict_proba([message])[0]) * 100

    return jsonify({
        "prediction": prediction,
        "confidence": round(confidence,2)
    })


if __name__ == "__main__":
    app.run(debug=True)