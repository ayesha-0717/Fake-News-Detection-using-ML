from flask import Flask, render_template, request
import joblib

app = Flask(__name__)

# Load the trained machine learning model
model = joblib.load("fake_news_model.pkl")

@app.route("/", methods=["GET", "POST"])
def home():

    result = None
    confidence = None
    news_text = ""

    if request.method == "POST":

        news_text = request.form.get("news", "").strip()

        if news_text:
            prediction = model.predict([news_text])[0]

            probabilities = model.predict_proba([news_text])[0]

            confidence = round(max(probabilities) * 100, 2)

            if prediction == 1:
                result = "REAL NEWS"
            else:
                result = "FAKE NEWS"

    return render_template(
        "index.html",
        result=result,
        confidence=confidence,
        news_text=news_text
    )

if __name__ == "__main__":
    app.run(debug=True)