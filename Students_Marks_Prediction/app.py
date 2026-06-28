from flask import Flask, render_template, request
import joblib

app = Flask(__name__)

# Load the trained model
model = joblib.load("model.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    hours = float(request.form["hours"])

    prediction = model.predict([[hours]])

    result = f"Predicted Marks: {prediction[0]:.2f}"

    return render_template("index.html", prediction=result)

if __name__ == "__main__":
    app.run(debug=True)