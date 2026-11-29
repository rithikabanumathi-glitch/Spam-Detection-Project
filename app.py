from pathlib import Path
import pickle
import re

from flask import Flask, jsonify, render_template, request


BASE_DIR = Path(__file__).resolve().parent

app = Flask(__name__)

with (BASE_DIR / "tfidf_vectorizer.pkl").open("rb") as file:
    vectorizer = pickle.load(file)

with (BASE_DIR / "spam_model.pkl").open("rb") as file:
    model = pickle.load(file)


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-zA-Z0-9\s]", "", text)
    return re.sub(r"\s+", " ", text).strip()


@app.get("/")
def index():
    return render_template("index.html")


@app.post("/predict")
def predict():
    if request.is_json:
        payload = request.get_json(silent=True)
        message = payload.get("message", "") if isinstance(payload, dict) else ""
    else:
        message = request.form.get("message", "")

    if not isinstance(message, str):
        return jsonify({"error": "Message must be text."}), 400
    message = message.strip()

    if not message:
        return jsonify({"error": "Please enter an SMS message."}), 400
    if len(message) > 1000:
        return jsonify({"error": "Message must be 1000 characters or fewer."}), 400

    features = vectorizer.transform([clean_text(message)])
    prediction = int(model.predict(features)[0])
    probabilities = model.predict_proba(features)[0]

    confidence = round(float(max(probabilities)) * 100)
    is_spam = prediction == 1

    return jsonify({
        "label": "Spam" if is_spam else "Ham",
        "is_spam": is_spam,
        "confidence": confidence,
    })


if __name__ == "__main__":
    app.run(debug=True)
