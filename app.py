from flask import Flask, render_template, request
import joblib
import xgboost as xgb

app = Flask(__name__)

# Load model, vectorizer, and threshold
model = joblib.load("final_fake_job_detector.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")
best_threshold = joblib.load("best_threshold.pkl")

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():
    description = request.form.get("description")

    if not description:
        return render_template("index.html", prediction="Please enter a job description.")

    # Transform input
    X = vectorizer.transform([description])
    dmatrix = xgb.DMatrix(X)

    # Get probability
    prob = model.predict(dmatrix)[0]
    prediction = 1 if prob > best_threshold else 0

    result = "Fake Job Posting" if prediction == 1 else "Real Job Posting"

    return render_template("index.html", prediction=result)

if __name__ == '__main__':
    app.run(debug=True)
